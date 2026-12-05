from pathlib import Path

import pytest

from benchmark.faults import FAULT_TYPES, build_scenario
from benchmark.tiny_world import tiny_world
from investigator import bench
from investigator.llm.fake import FakeProvider
from investigator.llm.types import ProviderError
from investigator.scoring import BenchmarkReport
from test_runner import rule_based_llm  # shared stand-in LLM


class NamedFake(FakeProvider):
    name = "gemini"  # so recordings made here match the real provider's cache keys


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # .env lookups and runs/ output stay inside the temp dir
    monkeypatch.setattr(bench, "load_env", lambda *a, **k: None)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "test/model:free")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    world = tiny_world()
    scen = tmp_path / "scen"
    scen.mkdir()
    for f in FAULT_TYPES:
        s = build_scenario(f, world)
        (scen / f"{s.scenario_id}.json").write_text(s.model_dump_json())
    return {"scen": str(scen), "cache": str(tmp_path / "cache"), "out": str(tmp_path / "report.json")}


def args(env, *extra):
    return ["--scenarios", env["scen"], "--cache", env["cache"], "--out", env["out"],
            "--repeats", "2", "--pause", "0", *extra]


def test_full_run_writes_a_valid_report_then_replay_needs_no_key_or_provider(env, monkeypatch, capsys):
    real_make_provider = bench.make_provider
    monkeypatch.setattr(bench, "make_provider", lambda name, env=None: NamedFake(rule_based_llm))
    assert bench.main(args(env)) == 0
    out = capsys.readouterr().out
    assert "correct 10/10" in out and "report written to" in out
    assert "baseline:threshold_rule" in out and "incident attribution" in out
    report = BenchmarkReport.model_validate_json(Path(env["out"]).read_text())
    assert report.meta.model == "test/model:free" and report.meta.created_at
    assert report.summary.live_calls == 10
    assert set(report.baselines) == {"majority", "threshold_rule", "rules_only"}
    assert report.baselines["majority"].summary.live_calls == 0

    monkeypatch.setattr(bench, "make_provider", real_make_provider)  # real factory, no API key set
    assert bench.main(args(env, "--mode", "replay")) == 0
    replayed = BenchmarkReport.model_validate_json(Path(env["out"]).read_text())
    assert replayed.summary.live_calls == 0 and replayed.summary.cached_calls == 10
    assert [o.verdict for o in replayed.outcomes] == [o.verdict for o in report.outcomes]


def test_provider_outage_aborts_cleanly_and_writes_no_report(env, monkeypatch, capsys):
    monkeypatch.setattr(bench, "make_provider",
                        lambda name, env=None: NamedFake([ProviderError("HTTP 503: down")]))
    assert bench.main(args(env)) == 3
    out = capsys.readouterr().out
    assert "ABORTED after 0 of 10 runs" in out and "re-run the same command" in out
    import os
    assert not os.path.exists(env["out"])


def test_budget_exhaustion_aborts_and_resume_finishes_from_the_cache(env, monkeypatch, capsys):
    monkeypatch.setattr(bench, "make_provider", lambda name, env=None: NamedFake(rule_based_llm))
    assert bench.main(args(env, "--max-live-calls", "4")) == 3
    assert "ABORTED after 4 of 10 runs" in capsys.readouterr().out
    assert bench.main(args(env, "--max-live-calls", "20")) == 0
    report = BenchmarkReport.model_validate_json(Path(env["out"]).read_text())
    assert report.summary.n_runs == 10
    assert report.summary.cached_calls == 4 and report.summary.live_calls == 6


def test_setup_problems_return_exit_code_2(env, monkeypatch, capsys):
    assert bench.main(args(env, "--scenarios", "no/such/dir")) == 2
    assert "setup problem" in capsys.readouterr().out
    assert bench.main(args(env)) == 2  # real factory with no GEMINI_API_KEY in live mode
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().out
    monkeypatch.delenv("LLM_MODEL")
    assert bench.main(args(env)) == 2
    assert "LLM_PROVIDER and LLM_MODEL" in capsys.readouterr().out


def test_cli_refuses_to_run_on_invalid_scenarios(env, monkeypatch, capsys):
    import json
    import pathlib
    monkeypatch.setattr(bench, "make_provider", lambda name, env=None: NamedFake(rule_based_llm))
    path = next(pathlib.Path(env["scen"]).glob("inc-*.json"))
    data = json.loads(path.read_text())
    data["label"]["is_incident"] = not data["label"]["is_incident"]  # now contradicts the metrics
    path.write_text(json.dumps(data))
    assert bench.main(args(env)) == 2
    out = capsys.readouterr().out
    assert "setup problem" in out and "ADR 004" in out


def test_dev_is_the_default_split_and_test_must_be_requested(env, monkeypatch, capsys):
    import json
    import pathlib
    monkeypatch.setattr(bench, "make_provider", lambda name, env=None: NamedFake(rule_based_llm))
    path = sorted(pathlib.Path(env["scen"]).glob("inc-*.json"))[0]
    data = json.loads(path.read_text())
    data["split"] = "test"
    path.write_text(json.dumps(data))

    assert bench.main(args(env)) == 0
    dev = BenchmarkReport.model_validate_json(Path(env["out"]).read_text())
    assert dev.meta.split == "dev" and dev.summary.n_scenarios == 4
    assert "NOTE: running" not in capsys.readouterr().out

    # the freeze guard has its own tests (test_freeze.py); here it is satisfied
    monkeypatch.setattr(bench.freeze, "frozen_run_problems", lambda *a, **k: ([], {}))
    assert bench.main(args(env, "--split", "test")) == 0
    test = BenchmarkReport.model_validate_json(Path(env["out"]).read_text())
    assert test.meta.split == "test" and test.summary.n_scenarios == 1
    assert "NOTE: running the test split" in capsys.readouterr().out

    assert bench.main(args(env, "--split", "all")) == 0
    assert BenchmarkReport.model_validate_json(Path(env["out"]).read_text()).summary.n_scenarios == 5
