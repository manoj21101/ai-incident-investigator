from typing import Literal

from pydantic import BaseModel, Field

from target_app.evaluate import QuestionResult
from target_app.index import IndexManifest

FaultType = Literal[
    "no_fault",
    "red_herring",
    "harmless_change",
    "retrieval_depth",
    "missing_document",
    "embedding_mismatch",
    "stale_index",
    # test-only families (never in dev): new mechanisms behind existing root-cause labels
    "embedding_drift",
    "stale_corpus",
]

# ADR 004: a run is a detectable regression if recall or MRR drops by this much.
REGRESSION_THRESHOLD = 0.10

# What an investigator is allowed to see. Withheld fields are removed from the data
# itself (set to None), not merely hidden by the prompt, so no tool can read them later.
EvidenceLevel = Literal["full", "metrics_only"]
EVIDENCE_LEVELS: tuple[str, ...] = ("full", "metrics_only")
WITHHELD_BY_LEVEL: dict[str, tuple[str, ...]] = {
    "full": (),
    "metrics_only": (
        "serving_config",
        "serving_config_hash",
        "serving_index_hash",
        "query_embedder_name",
        "index_manifest",
        "baseline_config",
        "baseline_manifest",
    ),
}

Split = Literal["dev", "test"]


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
    """Everything the investigator is allowed to see. No ground truth in here.
    Fields that a level withholds are None."""

    serving_config: dict | None = None
    serving_config_hash: str | None = None
    serving_index_hash: str | None = None
    query_embedder_name: str | None = None
    index_manifest: IndexManifest | None = None
    baseline_config: dict | None = None
    baseline_manifest: IndexManifest | None = None
    baseline_metrics: MetricSummary
    observed_metrics: MetricSummary
    delta_recall: float
    delta_mrr: float
    question_results: list[QuestionResult]

    def withheld_fields(self) -> list[str]:
        return [name for name in WITHHELD_BY_LEVEL["metrics_only"] if getattr(self, name) is None]


def redact(evidence: IncidentEvidence, level: str) -> IncidentEvidence:
    """Return the evidence an investigator may see at this level."""
    if level not in WITHHELD_BY_LEVEL:
        raise ValueError(f"unknown evidence level: {level}")
    withheld = WITHHELD_BY_LEVEL[level]
    if not withheld:
        return evidence
    update: dict = {name: None for name in withheld}
    # the observed k would reveal a lowered serving top_k, so report it as the baseline's k
    update["observed_metrics"] = evidence.observed_metrics.model_copy(
        update={"k": evidence.baseline_metrics.k}
    )
    return evidence.model_copy(update=update)


class ScenarioLabel(BaseModel):
    """Ground truth. Used only for scoring, never shown to an investigator."""

    fault_type: FaultType
    is_incident: bool
    crosses_threshold: bool
    root_cause: str
    fix_hint: str
    seed: int
    params: dict = Field(default_factory=dict)
    confounder: str | None = None  # a harmless change stacked on top of the real fault


class Scenario(BaseModel):
    scenario_id: str  # opaque on purpose: must not leak the fault type
    label: ScenarioLabel
    evidence: IncidentEvidence  # already redacted to evidence_level
    evidence_level: EvidenceLevel = "full"
    split: Split = "dev"  # both levels of one incident always share a split

    def investigator_view(self) -> IncidentEvidence:
        return self.evidence
