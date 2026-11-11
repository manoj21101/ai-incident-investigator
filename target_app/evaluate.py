from pydantic import BaseModel

from .eval_schema import EvalQuestion
from .index import VectorIndex


class QuestionResult(BaseModel):
    question_id: str
    gold_doc_ids: list[str]
    retrieved_doc_ids: list[str]  # de-duplicated, in rank order
    recall: float
    reciprocal_rank: float


class RetrievalReport(BaseModel):
    config_hash: str
    k: int
    n_questions: int
    recall_at_k: float
    mrr: float
    results: list[QuestionResult]


def evaluate_retrieval(
    index: VectorIndex, questions: list[EvalQuestion], k: int | None = None
) -> RetrievalReport:
    if not questions:
        raise ValueError("no questions to evaluate")
    k = k or index.config.top_k

    results = []
    for q in questions:
        hits = index.search(q.question, k=k)
        # top-k is over chunks; several chunks can come from one doc
        retrieved = list(dict.fromkeys(h.doc_id for h in hits))
        gold = set(q.gold_doc_ids)
        recall = len(gold & set(retrieved)) / len(gold)
        rr = next((1 / (i + 1) for i, d in enumerate(retrieved) if d in gold), 0.0)
        results.append(
            QuestionResult(
                question_id=q.id,
                gold_doc_ids=q.gold_doc_ids,
                retrieved_doc_ids=retrieved,
                recall=recall,
                reciprocal_rank=rr,
            )
        )

    n = len(results)
    return RetrievalReport(
        config_hash=index.config.config_hash(),
        k=k,
        n_questions=n,
        recall_at_k=sum(r.recall for r in results) / n,
        mrr=sum(r.reciprocal_rank for r in results) / n,
        results=results,
    )