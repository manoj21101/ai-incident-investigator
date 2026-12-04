import json

from benchmark.faults import FAULT_TYPES
from benchmark.generate import main
from benchmark.schemas import Scenario

NAMES = ["zebra", "otter", "falcon", "maple", "cobalt", "quartz"]


def write_tiny_dataset(root):
    corpus = root / "corpus"
    corpus.mkdir()
    for n in NAMES:
        (corpus / f"{n}.md").write_text(
            f"{n.capitalize()} service limit: {n} requests are capped per minute "
            f"and {n} clients must wait before retrying."
        )
    rows = [
        {"id": f"s{i}", "question": f"What caps {n} requests per minute?",
         "gold_doc_ids": [n], "gold_answer": "x", "kind": "single_fact"}
        for i, n in enumerate(NAMES)
    ]
    rows += [
        {"id": f"p{i}", "question": f"Compare the {a} and {b} limits.",
         "gold_doc_ids": [a, b], "gold_answer": "x", "kind": "single_fact"}
        for i, (a, b) in enumerate([("zebra", "otter"), ("falcon", "maple"), ("cobalt", "quartz")])
    ]
    eval_path = root / "q.jsonl"
    eval_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return corpus, eval_path


def run(tmp_path, out_name="scen"):
    corpus, eval_path = write_tiny_dataset(tmp_path) if not (tmp_path / "corpus").exists() \
        else (tmp_path / "corpus", tmp_path / "q.jsonl")
    out = tmp_path / out_name
    code = main(["--corpus", str(corpus), "--eval", str(eval_path),
                 "--out", str(out), "--fake-embedder"])
    return code, out


def read_scenarios(out):
    return [Scenario.model_validate_json(f.read_text()) for f in sorted(out.glob("inc-*.json"))]


def test_default_generation_covers_the_grid_and_every_written_scenario_obeys_adr_004(tmp_path, capsys):
    code, out = run(tmp_path)
    text = capsys.readouterr().out
    scenarios = read_scenarios(out)
    files = sorted(out.glob("inc-*.json"))
    assert scenarios and len(scenarios) % 2 == 0  # two levels per kept incident
    assert all(f.stem == s.scenario_id for f, s in zip(files, scenarios))
    assert len({s.scenario_id for s in scenarios}) == len(scenarios)
    assert {s.evidence_level for s in scenarios} == {"full", "metrics_only"}
    assert {"dev", "test"} <= {s.split for s in scenarios}
    assert all(s.label.crosses_threshold == s.label.is_incident for s in scenarios)
    assert {"retrieval_depth", "missing_document", "embedding_mismatch", "no_fault"} <= \
        {s.label.fault_type for s in scenarios}
    assert "baseline" in text and "wrote" in text and code == 0  # exclusions do not fail without --strict


def test_levels_of_one_incident_share_a_split(tmp_path):
    _, out = run(tmp_path)
    by_incident: dict = {}
    for s in read_scenarios(out):
        key = (s.label.fault_type, s.label.seed, json.dumps(s.label.params, sort_keys=True), s.label.confounder)
        by_incident.setdefault(key, []).append(s)
    assert all(len(v) == 2 and v[0].split == v[1].split for v in by_incident.values())


def test_excluded_recipes_are_reported_and_strict_turns_them_into_an_error(tmp_path, capsys):
    corpus, eval_path = write_tiny_dataset(tmp_path)
    base = ["--corpus", str(corpus), "--eval", str(eval_path), "--out", str(tmp_path / "s"), "--fake-embedder"]
    code = main(base)
    text = capsys.readouterr().out
    strict_code = main(base + ["--strict"])
    excluded = "recipe(s) that violate ADR 004" in text
    assert code == 0 and strict_code == (1 if excluded else 0)
    if excluded:
        assert "EXCLUDED" in text and "Redesign them; do not move the threshold" in text


def test_base_grid_and_single_level_options(tmp_path):
    corpus, eval_path = write_tiny_dataset(tmp_path)
    out = tmp_path / "base_full_only"
    main(["--corpus", str(corpus), "--eval", str(eval_path), "--out", str(out),
          "--fake-embedder", "--grid", "base", "--levels", "full"])
    scenarios = read_scenarios(out)
    assert len(scenarios) == len(FAULT_TYPES) and {s.evidence_level for s in scenarios} == {"full"}
    assert {s.label.fault_type for s in scenarios} == set(FAULT_TYPES)


def test_generate_is_deterministic_and_replaces_old_files(tmp_path):
    _, out = run(tmp_path)
    (out / "inc-stale.json").write_text("{}")  # leftover from an older run
    first = {f.name: f.read_text() for f in out.glob("inc-*.json") if f.stem != "inc-stale"}
    run(tmp_path)
    assert not (out / "inc-stale.json").exists()
    assert {f.name: f.read_text() for f in out.glob("inc-*.json")} == first
