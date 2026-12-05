import json
from pathlib import Path

from app import build_demo_data as b
from investigator.scoring import BenchmarkReport


def test_mcnemar_exact_values():
    assert b.mcnemar_p(0, 0) == 1.0
    assert b.mcnemar_p(6, 0) == 0.0312  # 2 x (1/2)^6
    assert b.mcnemar_p(1, 4) == 0.375


def test_dev_bundle_matches_the_committed_reports_and_holds_no_test_scenarios():
    data = b.build("benchmark/scenarios", "docs/results", include_test=False)
    assert list(data["splits"]) == ["dev"] and {s["split"] for s in data["scenarios"]} == {"dev"}
    rows = {r["investigator"]: r for r in data["splits"]["dev"]["table"]}
    for p in Path("docs/results").glob("*-dev-r1.json"):
        rep = BenchmarkReport.model_validate_json(p.read_text())
        name = b.LLM_ORDER[rep.meta.namespace]
        assert rows[name]["correct"] == rep.summary.correct
        assert rows[name]["metrics_only"] == rep.summary.level_correct.get("metrics_only", 0)
    assert rows["rules over L1 (no AI)"]["correct"] == 34
    assert data["meta"]["hash_matches"] is True
    json.dumps(data)  # serialisable


def test_test_split_cannot_be_bundled_before_the_frozen_run(tmp_path, capsys):
    empty = tmp_path / "results"
    empty.mkdir()
    assert b.main(["--results", str(empty), "--include-test", "--out", str(tmp_path / "x.json")]) == 2
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "x.json").exists()


def test_the_results_tabs_make_no_calls():
    src = Path("app/demo.py").read_text()
    for forbidden in ("investigator.llm", "LLMClient", "requests", "httpx", "make_provider"):
        assert forbidden not in src
