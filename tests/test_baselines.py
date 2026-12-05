import pytest
from test_runner import Scripted, diagnosis

from benchmark.faults import FAULT_TYPES, build_scenario
from benchmark.tiny_world import tiny_world
from investigator.base import InvestigationResult
from investigator.baselines import (
    MajorityClassInvestigator,
    ThresholdRuleInvestigator,
    majority_incident_label,
    majority_label,
    make_baselines,
    run_baselines,
)
from investigator.diagnosis import truth_label
from investigator.runner import run_benchmark
from investigator.scoring import BenchmarkReport, RunMeta, format_report, summarize

WORLD = tiny_world()


def scen(fault: str, level: str = "full", split: str = "dev", seed: int = 0):
    return build_scenario(fault, WORLD, seed=seed, level=level, split=split)


def test_majority_label_counts_true_labels_and_breaks_ties_deterministically():
    # two controls (no_fault and harmless_change both map to no_incident) beat one fault
    assert majority_label([scen("no_fault"), scen("red_herring"), scen("missing_document")]) == "no_incident"
    # a 1-1 tie goes to the label listed first in ROOT_CAUSES, whatever the input order
    a = [scen("retrieval_depth"), scen("missing_document")]
    assert majority_label(a) == majority_label(a[::-1]) == "retrieval_depth"


def test_majority_incident_label_ignores_controls():
    fit = [scen("no_fault"), scen("red_herring"), scen("embedding_mismatch")]
    assert majority_incident_label(fit) == "embedding_mismatch"
    with pytest.raises(ValueError):
        majority_incident_label([scen("no_fault")])


def test_baselines_refuse_to_be_fitted_on_test_labels():
    with pytest.raises(ValueError, match="dev"):
        make_baselines([scen("missing_document", split="test")])


def test_majority_answers_the_same_thing_whatever_the_evidence():
    b = MajorityClassInvestigator("missing_document")
    for f in ("no_fault", "embedding_mismatch"):
        r = b.investigate(scen(f).investigator_view())
        assert r.diagnosis.verdict == "missing_document" and r.records == [] and r.error is None


@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_threshold_rule_detection_matches_the_adr_004_label(fault):
    s = scen(fault)
    verdict = ThresholdRuleInvestigator("missing_document").investigate(s.investigator_view()).diagnosis.verdict
    assert (verdict != "no_incident") == s.label.crosses_threshold


def test_threshold_rule_gives_the_same_answer_at_both_evidence_levels():
    b = ThresholdRuleInvestigator("missing_document")
    for f in FAULT_TYPES:
        full = b.investigate(scen(f, "full").investigator_view()).diagnosis.verdict
        metrics = b.investigate(scen(f, "metrics_only").investigator_view()).diagnosis.verdict
        assert full == metrics


def test_run_baselines_scores_the_given_scenarios_with_no_calls():
    fit = [scen("missing_document"), scen("missing_document", seed=1), scen("no_fault")]
    target = [scen("no_fault"), scen("missing_document"), scen("retrieval_depth")]
    out = run_baselines(target, fit_on=fit)
    assert set(out) == {"majority", "threshold_rule", "rules_only"}
    maj, thr = out["majority"].summary, out["threshold_rule"].summary
    assert maj.n_runs == thr.n_runs == 3 and maj.live_calls == thr.live_calls == 0
    assert maj.correct == 1                   # only the missing_document scenario
    assert thr.control_correct == 1 and thr.incident_correct == 1  # rule misnames retrieval_depth
    assert "missing_document" in out["threshold_rule"].description


def test_report_prints_the_comparison_and_keeps_the_baselines_in_json():
    scenarios = sorted([scen("no_fault"), scen("missing_document"), scen("retrieval_depth"),
                        scen("retrieval_depth", "metrics_only")], key=lambda s: s.scenario_id)
    # stand-in for the LLM: a perfect oracle that peeks at the label (test-only)
    llm = Scripted([InvestigationResult(diagnosis=diagnosis(truth_label(s.label.fault_type)),
                                        error=None, records=[]) for s in scenarios])
    outcomes = run_benchmark(llm, scenarios, repeats=1)
    meta = RunMeta(investigator="oracle", provider="p", model="m", namespace="n", repeats=1,
                   scenario_ids=[s.scenario_id for s in scenarios])
    report = BenchmarkReport(meta=meta, summary=summarize(outcomes), outcomes=outcomes,
                             baselines=run_baselines(scenarios, fit_on=scenarios))
    text = format_report(report)
    assert "versus no-LLM baselines" in text and "baseline:threshold_rule" in text
    assert "retrieval_depth/metrics_only" in text and "incident attribution" in text
    # fitted on these scenarios, the commonest incident cause is retrieval_depth (2 of 3), so
    # the rule gets the control and both retrieval_depth runs, and misses missing_document
    assert report.summary.correct == 4 and report.baselines["threshold_rule"].summary.correct == 3
    again = BenchmarkReport.model_validate_json(report.model_dump_json())
    assert again.baselines == report.baselines
