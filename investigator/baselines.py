"""No-LLM reference investigators. Every LLM result is read against these.

- majority: always answers the most common true label of the dev split.
- threshold_rule: applies ADR 004 to the metrics. Below the threshold it says no_incident;
  above it, it names the most common incident cause of the dev split. It never reads
  configs, manifests or per-question results, so it behaves the same at every evidence level.

- rules_only: a hand-written decision list over the L1 measurements (no LLM). Its constants
  were set by looking at dev only and are frozen before any test run (tests pin them).

majority and threshold_rule are fitted on dev labels only (never on test). None make calls.
"""
from collections import Counter

from benchmark.schemas import IncidentEvidence, Scenario, is_detectable_regression

from .base import InvestigationResult
from .diagnosis import ROOT_CAUSES, Diagnosis, Hypothesis, truth_label
from .l1 import measure
from .runner import run_benchmark
from .scoring import BaselineSummary, summarize


def _most_common(labels: list[str]) -> str:
    """Most frequent label; ties go to the label listed first in ROOT_CAUSES (deterministic)."""
    if not labels:
        raise ValueError("cannot fit a baseline on zero labels")
    counts = Counter(labels)
    return min(counts, key=lambda lab: (-counts[lab], ROOT_CAUSES.index(lab)))


def majority_label(fit_on: list[Scenario]) -> str:
    return _most_common([truth_label(s.label.fault_type) for s in fit_on])


def majority_incident_label(fit_on: list[Scenario]) -> str:
    return _most_common([t for t in (truth_label(s.label.fault_type) for s in fit_on)
                         if t != "no_incident"])


def _diagnosis(cause: str, why: str) -> Diagnosis:
    return Diagnosis(verdict=cause, summary=why,
                     hypotheses=[Hypothesis(cause=cause, confidence=1.0, evidence=[why])])


class MajorityClassInvestigator:
    def __init__(self, label: str):
        self.label = label
        self.name = "majority"
        self.description = f"always '{label}' (most common true label in dev)"

    def investigate(self, evidence: IncidentEvidence, run_index: int = 0) -> InvestigationResult:
        return InvestigationResult(diagnosis=_diagnosis(self.label, "constant answer"),
                                   error=None, records=[])


class ThresholdRuleInvestigator:
    def __init__(self, incident_label: str):
        self.incident_label = incident_label
        self.name = "threshold_rule"
        self.description = (f"ADR 004 threshold: below it 'no_incident', above it "
                            f"'{incident_label}' (most common incident cause in dev)")

    def investigate(self, evidence: IncidentEvidence, run_index: int = 0) -> InvestigationResult:
        if is_detectable_regression(evidence.baseline_metrics, evidence.observed_metrics):
            d = _diagnosis(self.incident_label, "recall or MRR dropped by at least the threshold")
        else:
            d = _diagnosis("no_incident", "no drop crosses the threshold")
        return InvestigationResult(diagnosis=d, error=None, records=[])


# Frozen 2026-12-05 from the dev split only. On dev metrics_only, the mean top score fell by
# 0.40 to 0.43 for every unrelated query encoder and by at most 0.04 for everything else; the
# cut sits at the midpoint of that gap. Changing a constant means editing tests/test_l1.py too.
TOP_SCORE_DROP = -0.22


class RulesOnlyInvestigator:
    """Decision list over L1 measurements, first match wins:
    1. no ADR 004 regression                                  -> no_incident
    2. no query returned as many distinct documents as k      -> retrieval_depth
    3. mean top score fell by at least |TOP_SCORE_DROP|        -> embedding_mismatch
    4. some gold document is in no query's result list        -> missing_document
    5. otherwise                                              -> inconclusive
    It never answers stale_index: no dev incident had that cause, so no rule was written for it."""

    name = "rules_only"
    description = ("decision list over L1 measurements: threshold, then documents per query < k, "
                   f"then mean top score change <= {TOP_SCORE_DROP}, then a gold document in no "
                   "result list, else inconclusive")

    def investigate(self, evidence: IncidentEvidence, run_index: int = 0) -> InvestigationResult:
        f = measure(evidence)
        if not is_detectable_regression(evidence.baseline_metrics, evidence.observed_metrics):
            d = _diagnosis("no_incident", "no drop crosses the threshold")
        elif f.distinct_documents_per_query_max < f.configured_k:
            d = _diagnosis("retrieval_depth", "every result list is shorter than k")
        elif f.mean_top_score.delta is not None and f.mean_top_score.delta <= TOP_SCORE_DROP:
            d = _diagnosis("embedding_mismatch", "mean top score fell sharply")
        elif f.gold_documents_in_no_result_list > 0:
            d = _diagnosis("missing_document", "a gold document appears in no result list")
        else:
            return InvestigationResult(diagnosis=Diagnosis(
                verdict="inconclusive", summary="no rule matched",
                hypotheses=[Hypothesis(cause="inconclusive", confidence=1.0)]), error=None, records=[])
        return InvestigationResult(diagnosis=d, error=None, records=[])


def make_baselines(fit_on: list[Scenario]):
    if any(s.split != "dev" for s in fit_on):
        raise ValueError("baselines may only be fitted on dev scenarios")
    return [MajorityClassInvestigator(majority_label(fit_on)),
            ThresholdRuleInvestigator(majority_incident_label(fit_on)),
            RulesOnlyInvestigator()]


def run_baselines(scenarios: list[Scenario], fit_on: list[Scenario]) -> dict[str, BaselineSummary]:
    """Score every baseline on exactly the scenarios the main investigator saw (1 repeat:
    they are deterministic, so repeats would only copy the same answers)."""
    out: dict[str, BaselineSummary] = {}
    for b in make_baselines(fit_on):
        outcomes = run_benchmark(b, scenarios, repeats=1)
        out[b.name] = BaselineSummary(description=b.description, summary=summarize(outcomes))
    return out
