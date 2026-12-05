import re

import pytest

from benchmark.faults import FAULT_TYPES, build_scenario
from benchmark.tiny_world import tiny_world
from investigator import baselines
from investigator.baselines import TOP_SCORE_DROP, RulesOnlyInvestigator
from investigator.diagnosis import ROOT_CAUSES, truth_label
from investigator.l1 import Findings, ManifestFindings, measure, render_findings

WORLD = tiny_world()

# Words that name or hint at a cause. L1 reports measurements; conclusions are someone else's job.
BANNED = sorted({*ROOT_CAUSES, *(w for c in ROOT_CAUSES for w in c.split("_")),
                 "absent", "wrong", "drift", "degraded", "broken", "outdated", "lowered",
                 "suggest", "suggests", "likely", "indicates", "because", "cause", "fault",
                 "diagnosis", "probably", "regression"} - {"no", "index", "document"})


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower().replace("_", " ")))


def all_field_names(model) -> set[str]:
    names = set(model.model_fields)
    for sub in (ManifestFindings,):
        names |= set(sub.model_fields)
    return names


def scen(fault, level="metrics_only", **kw):
    return build_scenario(fault, WORLD, level=level, **kw)


@pytest.mark.parametrize("level", ["full", "metrics_only"])
@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_rendered_findings_contain_no_cause_words(fault, level):
    text = render_findings(measure(scen(fault, level).evidence))
    leaked = words(text) & set(BANNED)
    assert not leaked, f"L1 output names a cause: {leaked}\n{text}"


def test_field_names_contain_no_cause_words():
    leaked = {w for name in all_field_names(Findings) for w in words(name)} & set(BANNED)
    assert not leaked


def test_the_guard_itself_catches_a_leak():
    assert words("gold documents suggest a missing_document") & set(BANNED) == {"suggest", "missing"}


def test_measure_reads_only_evidence_and_is_deterministic():
    s = scen("retrieval_depth")
    assert measure(s.evidence) == measure(s.investigator_view())
    assert measure(s.evidence).model_dump_json() == measure(s.evidence).model_dump_json()


def test_metrics_only_has_no_manifest_block_and_full_has_one():
    assert measure(scen("missing_document").evidence).manifest is None
    m = measure(scen("missing_document", "full").evidence).manifest
    assert m is not None and m.documents_only_in_baseline_index == 2
    assert m.documents_in_baseline_index - m.documents_in_serving_index == 2
    assert "not available at this evidence level" in render_findings(measure(scen("no_fault").evidence))


def test_baseline_values_are_carried_next_to_observed_values():
    f = measure(scen("embedding_mismatch").evidence)
    ev = scen("embedding_mismatch").evidence
    assert f.recall_at_k.baseline == ev.baseline_metrics.recall_at_k
    assert f.recall_at_k.delta == pytest.approx(ev.delta_recall, abs=1e-6)
    assert "baseline" in render_findings(f) and "change" in render_findings(f)


def test_signatures_of_each_dev_family_show_up_as_numbers():
    depth = measure(scen("retrieval_depth").evidence)  # serving top_k=1
    assert depth.distinct_documents_per_query_max == 1 < depth.configured_k
    healthy = measure(scen("no_fault").evidence)
    assert healthy.distinct_documents_per_query_max == healthy.configured_k
    missing = measure(scen("missing_document").evidence)
    assert missing.gold_documents_in_no_result_list == 2
    assert missing.failed_questions_whose_missed_gold_is_in_no_result_list == missing.questions_with_recall_below_1
    emb = measure(scen("embedding_mismatch").evidence)
    assert emb.mean_top_score.delta < 0


def test_full_manifest_block_reports_config_changes_and_encoder_names():
    m = measure(scen("retrieval_depth", "full", confounder="chunk128").evidence).manifest
    assert {(c.field, c.baseline, c.observed) for c in m.config_changes} == {
        ("top_k", "5", "1"), ("chunk_size", "512", "128")}
    assert m.query_and_index_encoder_names_equal is True
    e = measure(scen("embedding_mismatch", "full").evidence).manifest
    assert e.query_and_index_encoder_names_equal is False and e.config_changes == []


def test_rules_only_constants_are_frozen():
    # Changing these after seeing test numbers would make the test split worthless.
    assert TOP_SCORE_DROP == -0.22
    assert [b.name for b in baselines.make_baselines([scen("missing_document")])][-1] == "rules_only"


def test_rules_only_on_the_real_dev_split_is_pinned():
    """The rules were written from dev, so dev is not evidence they work; this pins the dev
    score so a later edit cannot quietly change them. The honest number comes from test."""
    from investigator.runner import load_scenarios
    dev = load_scenarios("benchmark/scenarios", split="dev")
    rules = RulesOnlyInvestigator()
    wrong = [(s.scenario_id, s.label.fault_type, s.evidence_level) for s in dev
             if rules.investigate(s.evidence).diagnosis.verdict != truth_label(s.label.fault_type)]
    assert len(dev) == 34 and wrong == []


def test_rules_fire_in_order_on_edited_evidence():
    rules = RulesOnlyInvestigator()
    depth = scen("retrieval_depth")  # crosses the threshold, every list has 1 document
    assert rules.investigate(depth.evidence).diagnosis.verdict == "retrieval_depth"
    # same evidence but a collapsed top score: depth still wins, because it is checked first
    collapsed = depth.evidence.model_copy(update={"observed_metrics": depth.evidence.observed_metrics.model_copy(
        update={"mean_top_score": depth.evidence.baseline_metrics.mean_top_score - 0.5})})
    assert rules.investigate(collapsed).diagnosis.verdict == "retrieval_depth"


def test_rules_only_abstains_when_no_rule_matches():
    s = scen("missing_document")
    ev = s.evidence.model_copy(update={"question_results": [
        r.model_copy(update={"retrieved_doc_ids": sorted({*r.retrieved_doc_ids, *r.gold_doc_ids, "x", "y", "z", "w", "v"})})
        for r in s.evidence.question_results]})
    assert RulesOnlyInvestigator().investigate(ev).diagnosis.verdict == "inconclusive"
