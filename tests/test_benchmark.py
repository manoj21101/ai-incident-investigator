import pytest

from benchmark.faults import (DEFERRED_FAULTS, FAULT_TYPES, World, build_scenario, make_world, scenario_id,)
from benchmark.schemas import MetricSummary, Scenario, is_detectable_regression
from target_app.embedder import HashingEmbedder
from target_app.eval_schema import EvalQuestion

NAMES = ["zebra", "otter", "falcon", "maple", "cobalt", "quartz"]
DOCS = {
    n: f"{n.capitalize()} service limit: {n} requests are capped per minute "
    f"and {n} clients must wait before retrying."
    for n in NAMES
}


def _q(qid: str, text: str, gold: list[str]) -> EvalQuestion:
    return EvalQuestion(id=qid, question=text, gold_doc_ids=gold,
                        gold_answer="x", kind="single_fact")


QUESTIONS = [_q(f"s{i}", f"What caps {n} requests per minute?", [n]) for i, n in enumerate(NAMES)]
QUESTIONS += [
    _q("p1", "Compare the zebra and otter limits.", ["zebra", "otter"]),
    _q("p2", "Compare the falcon and maple limits.", ["falcon", "maple"]),
    _q("p3", "Compare the cobalt and quartz limits.", ["cobalt", "quartz"]),
]


def world() -> World:
    return make_world(DOCS, QUESTIONS, HashingEmbedder(), HashingEmbedder(salt="other"))


def ms(recall: float, mrr: float) -> MetricSummary:
    return MetricSummary(k=5, recall_at_k=recall, mrr=mrr, mean_top_score=0.5)


def test_world_baseline_is_healthy():
    w = world()
    assert w.baseline_report.recall_at_k == 1.0
    assert w.baseline_report.mrr == 1.0


def test_threshold_rule():
    base = ms(1.0, 0.8)
    assert is_detectable_regression(base, ms(0.9, 0.8))       # exactly 0.10 recall drop
    assert is_detectable_regression(base, ms(1.0, 0.7))       # exactly 0.10 MRR drop
    assert not is_detectable_regression(base, ms(0.93, 0.8))  # 2 of 28 questions
    assert not is_detectable_regression(base, ms(1.0, 0.95))  # small drop
    assert not is_detectable_regression(base, ms(1.0, 0.9))   # MRR rose


def test_scenario_ids_are_opaque_stable_and_distinct():
    ids = [scenario_id(f, 0) for f in FAULT_TYPES]
    assert len(set(ids)) == len(ids)
    assert ids == [scenario_id(f, 0) for f in FAULT_TYPES]
    for fault, sid in zip(FAULT_TYPES, ids):
        assert fault not in sid and sid.startswith("inc-")


def test_no_fault_control_changes_nothing():
    s = build_scenario("no_fault", world())
    assert s.evidence.delta_recall == 0 and s.evidence.delta_mrr == 0
    assert not s.label.is_incident and not s.label.crosses_threshold


def test_red_herring_changes_config_but_is_not_an_incident():
    s = build_scenario("red_herring", world())
    ev = s.evidence
    assert not s.label.is_incident and not s.label.crosses_threshold
    assert ev.serving_config["chunk_size"] == 128
    assert ev.serving_index_hash != ev.baseline_manifest.built_with_index_hash  # visible diff
    assert ev.index_manifest.built_with_index_hash == ev.serving_index_hash      # but consistent


def test_retrieval_depth_signature():
    s = build_scenario("retrieval_depth", world())
    ev = s.evidence
    assert ev.serving_config["top_k"] == 1
    # the index itself is untouched, so index hashes must still agree
    assert ev.index_manifest.built_with_index_hash == ev.serving_index_hash
    assert ev.index_manifest == ev.baseline_manifest
    assert ev.delta_recall < 0 and s.label.is_incident and s.label.crosses_threshold


def test_missing_document_signature_and_seed_control():
    w = world()
    a, b = build_scenario("missing_document", w, seed=0), build_scenario("missing_document", w, seed=0)
    assert a.model_dump_json() == b.model_dump_json()
    ev = a.evidence
    assert len(ev.index_manifest.doc_ids) == len(DOCS) - 2
    gone = set(ev.baseline_manifest.doc_ids) - set(ev.index_manifest.doc_ids)
    assert len(gone) == 2 and all(g in a.label.root_cause for g in gone)
    assert ev.delta_recall < 0 and a.label.crosses_threshold
    other = build_scenario("missing_document", w, seed=1)
    assert other.scenario_id != a.scenario_id


def test_embedding_mismatch_signature():
    s = build_scenario("embedding_mismatch", world())
    ev = s.evidence
    assert ev.query_embedder_name != ev.index_manifest.embedder_name
    assert ev.index_manifest == ev.baseline_manifest  # the index is fine
    assert ev.observed_metrics.mean_top_score < ev.baseline_metrics.mean_top_score
    assert s.label.is_incident


def test_stale_index_signature():
    s = build_scenario("stale_index", world())
    ev = s.evidence
    assert ev.index_manifest.built_with_index_hash != ev.serving_index_hash
    assert ev.index_manifest.chunk_count > ev.baseline_manifest.chunk_count
    assert s.label.is_incident


@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_evidence_never_leaks_ground_truth(fault):
    s = build_scenario(fault, world())
    blob = s.investigator_view().model_dump_json()
    for name in FAULT_TYPES:
        assert name not in blob
    assert s.label.root_cause not in blob


@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_scenarios_are_deterministic_and_roundtrip(fault):
    a, b = build_scenario(fault, world()), build_scenario(fault, world())
    assert a.model_dump_json() == b.model_dump_json()
    assert Scenario.model_validate_json(a.model_dump_json()) == a
    
def test_deferred_faults_are_not_generated():
    assert not set(DEFERRED_FAULTS) & set(FAULT_TYPES)