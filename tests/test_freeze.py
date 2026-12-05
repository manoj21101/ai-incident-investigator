import shutil
import subprocess

import pytest
from test_runner import rule_based_llm

from benchmark import freeze
from benchmark.faults import build_scenario
from benchmark.tiny_world import tiny_world
from investigator import bench
from investigator.llm.fake import FakeProvider
from investigator.scoring import BenchmarkReport

WORLD = tiny_world()
CLEAN_AT_TAG = freeze.GitState(commit="abc123", tag="test-run-1", dirty=[])


@pytest.fixture
def scen(tmp_path):
    d = tmp_path / "scen"
    d.mkdir()
    for fault, split in (("no_fault", "dev"), ("retrieval_depth", "dev"),
                         ("missing_document", "test"), ("embedding_mismatch", "test")):
        s = build_scenario(fault, WORLD, split=split)
        (d / f"{s.scenario_id}.json").write_text(s.model_dump_json())
    return d


def prereg(tmp_path, digest: str):
    p = tmp_path / "PREREGISTRATION.md"
    p.write_text(f"# Pre-registration\n\ntest_scenarios_sha256: {digest}\n")
    return p


def file_of(d, fault, split):
    from investigator.runner import load_scenarios
    s = next(x for x in load_scenarios(d, split=split) if x.label.fault_type == fault)
    return d / f"{s.scenario_id}.json"


def test_hash_covers_test_files_only_and_changes_when_one_does(scen):
    h, n = freeze.scenario_set_hash(scen, "test")
    assert n == 2 and freeze.scenario_set_hash(scen, "test")[0] == h  # deterministic
    dev = file_of(scen, "no_fault", "dev")
    dev.write_text(dev.read_text().replace('"fix_hint":"No action needed."', '"fix_hint":"edited"'))
    assert freeze.scenario_set_hash(scen, "test")[0] == h  # dev edits do not matter
    t = file_of(scen, "missing_document", "test")
    t.write_text(t.read_text() + " ")
    assert freeze.scenario_set_hash(scen, "test")[0] != h


def test_preregistered_hash_reads_only_a_well_formed_line(tmp_path):
    assert freeze.preregistered_hash(tmp_path / "missing.md") is None
    assert freeze.preregistered_hash(prereg(tmp_path, "a" * 64)) == "a" * 64
    bad = tmp_path / "bad.md"
    bad.write_text("test_scenarios_sha256: TODO\n")
    assert freeze.preregistered_hash(bad) is None


def test_a_clean_tagged_tree_with_the_registered_hash_is_allowed(scen, tmp_path):
    digest, _ = freeze.scenario_set_hash(scen)
    problems, prov = freeze.frozen_run_problems(scen, prereg(tmp_path, digest), CLEAN_AT_TAG)
    assert problems == []
    assert prov == {"git_commit": "abc123", "git_tag": "test-run-1", "test_scenarios_sha256": digest}


@pytest.mark.parametrize("state, needle", [
    (freeze.GitState("abc", "t1", [" M investigator/l0.py"]), "not clean"),
    (freeze.GitState("abc", None, []), "not at a tag"),
])
def test_dirty_or_untagged_trees_are_refused(scen, tmp_path, state, needle):
    digest, _ = freeze.scenario_set_hash(scen)
    problems, _ = freeze.frozen_run_problems(scen, prereg(tmp_path, digest), state)
    assert len(problems) == 1 and needle in problems[0]


def test_a_changed_test_split_or_missing_registration_is_refused(scen, tmp_path):
    problems, _ = freeze.frozen_run_problems(scen, prereg(tmp_path, "0" * 64), CLEAN_AT_TAG)
    assert len(problems) == 1 and "changed after it was frozen" in problems[0]
    problems, _ = freeze.frozen_run_problems(scen, tmp_path / "nope.md", CLEAN_AT_TAG)
    assert "no 'test_scenarios_sha256:' line" in problems[0]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_state_sees_tags_and_untracked_files(tmp_path):
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path,
                       check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "a.txt").write_text("x")
    git("add", ".")
    git("commit", "-qm", "c")
    s = freeze.git_state(tmp_path)
    assert s.dirty == [] and s.tag is None and s.commit
    git("tag", "test-run-1")
    assert freeze.git_state(tmp_path).tag == "test-run-1"
    (tmp_path / "new.txt").write_text("y")
    assert freeze.git_state(tmp_path).dirty == ["?? new.txt"]


class NamedFake(FakeProvider):
    name = "gemini"


@pytest.fixture
def bench_env(tmp_path, monkeypatch, scen):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "load_env", lambda *a, **k: None)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "test/model")
    monkeypatch.setattr(bench, "make_provider", lambda name, env=None: NamedFake(rule_based_llm))
    return ["--scenarios", str(scen), "--cache", str(tmp_path / "c"), "--out",
            str(tmp_path / "r.json"), "--repeats", "1", "--pause", "0"]


@pytest.mark.parametrize("split", ["test", "all"])
def test_bench_refuses_the_test_split_unless_frozen(bench_env, monkeypatch, capsys, split):
    monkeypatch.setattr(freeze, "git_state", lambda cwd=".": freeze.GitState("abc", None, ["?? x"]))
    assert bench.main(bench_env + ["--split", split]) == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out and "not clean" in out and "not at a tag" in out


def test_bench_runs_a_frozen_test_split_and_records_provenance(bench_env, monkeypatch, scen, tmp_path):
    digest, _ = freeze.scenario_set_hash(scen)
    monkeypatch.setattr(freeze, "git_state", lambda cwd=".": CLEAN_AT_TAG)
    args = bench_env + ["--split", "test", "--prereg", str(prereg(tmp_path, digest))]
    assert bench.main(args) == 0
    meta = BenchmarkReport.model_validate_json((tmp_path / "r.json").read_text()).meta
    assert (meta.git_tag, meta.git_commit, meta.test_scenarios_sha256) == ("test-run-1", "abc123", digest)


def test_dev_runs_need_no_tag_or_registration(bench_env, monkeypatch):
    monkeypatch.setattr(freeze, "git_state", lambda cwd=".": pytest.fail("dev must not check git"))
    assert bench.main(bench_env) == 0
