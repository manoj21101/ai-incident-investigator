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


def test_generate_writes_one_valid_scenario_per_fault(tmp_path, capsys):
    code, out = run(tmp_path)
    files = sorted(out.glob("inc-*.json"))
    assert len(files) == len(FAULT_TYPES)
    scenarios = [Scenario.model_validate_json(f.read_text()) for f in files]
    assert {s.label.fault_type for s in scenarios} == set(FAULT_TYPES)
    assert all(f.stem == s.scenario_id for f, s in zip(files, scenarios))
    assert code in (0, 1)
    assert "baseline" in capsys.readouterr().out


def test_generate_is_deterministic_and_replaces_old_files(tmp_path):
    _, out = run(tmp_path)
    (out / "inc-stale.json").write_text("{}")  # leftover from an older run
    first = {f.name: f.read_text() for f in out.glob("inc-*.json") if f.stem != "inc-stale"}
    run(tmp_path)
    assert not (out / "inc-stale.json").exists()
    assert {f.name: f.read_text() for f in out.glob("inc-*.json")} == first