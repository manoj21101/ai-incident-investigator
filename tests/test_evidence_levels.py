import hashlib
import json

import pytest

from benchmark.faults import FAULT_TYPES, build_scenario, scenario_id
from benchmark.schemas import (
    EVIDENCE_LEVELS,
    WITHHELD_BY_LEVEL,
    IncidentEvidence,
    MetricSummary,
    Scenario,
    redact,
)
from benchmark.tiny_world import tiny_world
from investigator.l0 import build_messages, system_prompt
from investigator.render import render_evidence
from target_app.evaluate import QuestionResult
from target_app.index import IndexManifest

# Golden hashes of exactly what L0 receives for FULL evidence. If one of these fails, every
# recorded L0 response is invalidated and the cache will be re-spent. Change the prompt or
# the renderer only deliberately, and bump l0.NAMESPACE when you do.
GOLDEN_SYSTEM_PROMPT = "dbb5e11072b8937ce62843ae696ec554a0d62f47691e3ec4a7ed19a35ea324f8"
GOLDEN_RENDER = "cbb88ecb03f19232e762572a7d9e7ea8eccd156bca7ea5fe715872a0c0a6fccb"
GOLDEN_USER_MESSAGE = "32afd83bb37ebd4b947ffed40990db35d64cde28a954ac620d7485fd49621719"

WORLD = tiny_world()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def fixed_evidence() -> IncidentEvidence:
    baseline_manifest = IndexManifest(
        built_with_config_hash="cfg-base", built_with_index_hash="idx-base", embedder_name="emb-a",
        doc_ids=["alpha", "beta", "gamma", "delta"], chunk_count=4,
        chunks_per_doc={"alpha": 1, "beta": 1, "gamma": 1, "delta": 1})
    manifest = IndexManifest(
        built_with_config_hash="cfg-base", built_with_index_hash="idx-base", embedder_name="emb-a",
        doc_ids=["alpha", "beta"], chunk_count=2, chunks_per_doc={"alpha": 1, "beta": 1})
    cfg = {"chunk_size": 512, "chunk_overlap": 64, "top_k": 5, "embedding_model": "model-x"}
    results = [
        QuestionResult(question_id="q1", gold_doc_ids=["gamma"], retrieved_doc_ids=["alpha", "beta"],
                       recall=0.0, reciprocal_rank=0.0, top_score=0.41),
        QuestionResult(question_id="q2", gold_doc_ids=["alpha"], retrieved_doc_ids=["alpha"],
                       recall=1.0, reciprocal_rank=1.0, top_score=0.9),
        QuestionResult(question_id="q3", gold_doc_ids=["beta"], retrieved_doc_ids=["alpha", "beta"],
                       recall=1.0, reciprocal_rank=0.5, top_score=0.7),
    ]
    return IncidentEvidence(
        serving_config=cfg, serving_config_hash="cfg-base", serving_index_hash="idx-base",
        query_embedder_name="emb-a", index_manifest=manifest, baseline_config=cfg,
        baseline_manifest=baseline_manifest,
        baseline_metrics=MetricSummary(k=5, recall_at_k=1.0, mrr=0.8, mean_top_score=0.75),
        observed_metrics=MetricSummary(k=5, recall_at_k=0.667, mrr=0.5, mean_top_score=0.67),
        delta_recall=-0.333, delta_mrr=-0.3, question_results=results)


def test_full_evidence_prompts_are_byte_identical_to_the_recorded_ones():
    ev = fixed_evidence()
    assert sha(system_prompt()) == GOLDEN_SYSTEM_PROMPT
    assert sha(render_evidence(ev)) == GOLDEN_RENDER
    messages = build_messages(ev)
    assert sha(messages[0].content) == GOLDEN_SYSTEM_PROMPT
    assert sha(messages[1].content) == GOLDEN_USER_MESSAGE


def test_redact_full_changes_nothing_and_unknown_levels_are_rejected():
    ev = fixed_evidence()
    assert redact(ev, "full") == ev and ev.withheld_fields() == []
    with pytest.raises(ValueError, match="unknown evidence level"):
        redact(ev, "secret_level")


def test_metrics_only_removes_the_signature_fields_from_the_data_itself():
    ev = fixed_evidence()
    red = redact(ev, "metrics_only")
    for name in WITHHELD_BY_LEVEL["metrics_only"]:
        assert getattr(red, name) is None
    assert sorted(red.withheld_fields()) == sorted(WITHHELD_BY_LEVEL["metrics_only"])
    assert red.baseline_metrics == ev.baseline_metrics
    assert (red.delta_recall, red.delta_mrr) == (ev.delta_recall, ev.delta_mrr)
    assert red.question_results == ev.question_results
    assert ev.serving_config is not None  # the original is untouched
    # nothing about the hidden fields survives serialization either
    blob = red.model_dump_json()
    assert "idx-base" not in blob and "model-x" not in blob and "emb-a" not in blob


def test_redaction_hides_a_lowered_top_k_in_the_metric_header():
    scenario = build_scenario("retrieval_depth", WORLD, level="metrics_only")
    assert scenario.evidence.observed_metrics.k == scenario.evidence.baseline_metrics.k == 5
    full = build_scenario("retrieval_depth", WORLD, level="full")
    assert full.evidence.observed_metrics.k == 1  # the full view still shows it
    text = render_evidence(scenario.evidence)
    assert "top_k=1" not in text and "metrics (k=5)" in text


@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_metrics_only_render_leaks_neither_config_nor_embedders_nor_ground_truth(fault):
    scenario = build_scenario(fault, WORLD, level="metrics_only")
    text = render_evidence(scenario.evidence)
    for field in ("serving_config", "serving_index_hash", "query_embedder", "index", "baseline_config",
                  "baseline_index"):
        assert f"{field}: (not provided)" in text
    for secret in ("chunk_size=", "top_k=", "hashing-256", "built_with_index_hash"):
        assert secret not in text
    for name in list(FAULT_TYPES) + ["stale_index", "root_cause", "fix_hint"]:
        assert name not in text
    assert scenario.label.root_cause not in text


def test_the_prompt_mentions_unavailable_fields_only_when_something_is_withheld():
    full = build_messages(build_scenario("no_fault", WORLD).evidence)
    redacted = build_messages(build_scenario("no_fault", WORLD, level="metrics_only").evidence)
    assert "(not provided)" not in full[0].content
    assert "(not provided)" in redacted[0].content and "Do not guess" in redacted[0].content
    assert full[0].content != redacted[0].content


def test_scenario_ids_keep_full_ids_stable_and_separate_the_levels():
    import hashlib as h
    for fault in FAULT_TYPES:
        old_formula = "inc-" + h.sha256(f"{fault}:0".encode()).hexdigest()[:8]
        assert scenario_id(fault, 0) == scenario_id(fault, 0, "full") == old_formula
        redacted_id = scenario_id(fault, 0, "metrics_only")
        assert redacted_id != old_formula and fault not in redacted_id and "metrics" not in redacted_id


@pytest.mark.parametrize("level", EVIDENCE_LEVELS)
@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_every_level_keeps_the_adr_004_label_consistent_and_roundtrips(fault, level):
    s = build_scenario(fault, WORLD, level=level)
    assert s.evidence_level == level and s.label.crosses_threshold == s.label.is_incident
    assert Scenario.model_validate_json(s.model_dump_json()) == s
    assert s.investigator_view() == s.evidence


def test_old_scenario_files_without_the_new_field_still_load():
    s = build_scenario("missing_document", WORLD)
    data = json.loads(s.model_dump_json())
    del data["evidence_level"]
    assert Scenario.model_validate(data).evidence_level == "full"
