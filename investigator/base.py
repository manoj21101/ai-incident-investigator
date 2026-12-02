from typing import Protocol

from pydantic import BaseModel

from benchmark.schemas import IncidentEvidence

from .diagnosis import Diagnosis
from .llm.types import CallRecord


class InvestigationResult(BaseModel):
    diagnosis: Diagnosis | None  # None when the model never produced valid output
    error: str | None
    records: list[CallRecord]


class Investigator(Protocol):
    """Anything that turns evidence into a diagnosis (L0 now; L1 and L3 later)."""

    name: str

    def investigate(self, evidence: IncidentEvidence, run_index: int = 0) -> InvestigationResult: ...
