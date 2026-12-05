from typing import Literal

from pydantic import BaseModel, Field


class EvalQuestion(BaseModel):
    id: str
    question: str
    gold_doc_ids: list[str] = Field(min_length=1)
    gold_answer: str
    kind: Literal["single_fact", "versioned", "near_duplicate"]
