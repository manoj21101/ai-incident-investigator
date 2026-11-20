from typing import Literal

from pydantic import BaseModel

from target_app.evaluate import QuestionResult
from target_app.index import IndexManifest

FaultType = Literal[
    "no_fault",
    "red_herring",
    "retrieval_depth",
    "missing_document",
    "embedding_mismatch",
    "stale_index",
]

# ADR 004: a run is a detectable regression if recall or MRR drops by this much.
REGRESSION_THRESHOLD = 0.10


class MetricSummary(BaseModel):
    k: int
    recall_at_k: float
    mrr: float
    mean_top_score: float


def is_detectable_regression(
    baseline: MetricSummary, observed: MetricSummary, threshold: float = REGRESSION_THRESHOLD
) -> bool:
    eps = 1e-9  # guard against float rounding exactly at the threshold
    recall_drop = baseline.recall_at_k - observed.recall_at_k
    mrr_drop = baseline.mrr - observed.mrr
    return recall_drop >= threshold - eps or mrr_drop >= threshold - eps


class IncidentEvidence(BaseModel):
    """Everything the investigator is allowed to see. No ground truth in here."""

    serving_config: dict
    serving_config_hash: str
    serving_index_hash: str
    query_embedder_name: str
    index_manifest: IndexManifest
    baseline_config: dict
    baseline_manifest: IndexManifest
    baseline_metrics: MetricSummary
    observed_metrics: MetricSummary
    delta_recall: float
    delta_mrr: float
    question_results: list[QuestionResult]


class ScenarioLabel(BaseModel):
    """Ground truth. Used only for scoring, never shown to an investigator."""

    fault_type: FaultType
    is_incident: bool
    crosses_threshold: bool
    root_cause: str
    fix_hint: str
    seed: int


class Scenario(BaseModel):
    scenario_id: str  # opaque on purpose: must not leak the fault type
    label: ScenarioLabel
    evidence: IncidentEvidence

    def investigator_view(self) -> IncidentEvidence:
        return self.evidence