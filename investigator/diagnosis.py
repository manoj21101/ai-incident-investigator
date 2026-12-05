from typing import Literal, get_args

from pydantic import BaseModel, Field, model_validator

RootCause = Literal[
    "no_incident",
    "retrieval_depth",
    "missing_document",
    "embedding_mismatch",
    "stale_index",
    "inconclusive",
]
ROOT_CAUSES: tuple[str, ...] = get_args(RootCause)

ROOT_CAUSE_DEFINITIONS: dict[str, str] = {
    "no_incident": "no meaningful regression, or only harmless configuration changes",
    "retrieval_depth": "the serving top_k is lower than before, so fewer results are returned",
    "missing_document": "documents that should be searchable are absent from the index",
    "embedding_mismatch": "queries are embedded with a different model than the index was built with",
    "stale_index": "the index was built from an older configuration or corpus than the one now served",
    "inconclusive": "the evidence is not sufficient to choose a cause",
}


# Test-only fault families use a mechanism never seen in dev, but their cause is one the
# closed label list already defines, so the prompt (and every recording) stays unchanged.
UNSEEN_FAMILY_TRUTH: dict[str, str] = {
    "embedding_drift": "embedding_mismatch",  # query encoder is a different revision, not an unrelated model
    "stale_corpus": "stale_index",            # index built from an older version of some documents
}


def truth_label(fault_type: str) -> str:
    """Map a benchmark fault type to the label an investigator should output."""
    if fault_type in ("no_fault", "red_herring", "harmless_change"):
        return "no_incident"
    if fault_type in UNSEEN_FAMILY_TRUTH:
        return UNSEEN_FAMILY_TRUTH[fault_type]
    if fault_type in ROOT_CAUSES:
        return fault_type
    raise ValueError(f"unknown fault type: {fault_type}")


class Hypothesis(BaseModel):
    cause: RootCause
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list, max_length=8)


class Diagnosis(BaseModel):
    verdict: RootCause
    hypotheses: list[Hypothesis] = Field(min_length=1, max_length=3)
    summary: str = Field(max_length=600)

    @model_validator(mode="after")
    def _consistent(self):
        causes = [h.cause for h in self.hypotheses]
        if len(set(causes)) != len(causes):
            raise ValueError("hypotheses must have distinct causes")
        confidences = [h.confidence for h in self.hypotheses]
        if confidences != sorted(confidences, reverse=True):
            raise ValueError("hypotheses must be ordered best first with non-increasing confidence")
        if self.verdict != "inconclusive" and self.verdict != causes[0]:
            raise ValueError("verdict must equal the first hypothesis' cause unless it is 'inconclusive'")
        return self
