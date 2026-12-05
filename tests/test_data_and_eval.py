import pytest

from target_app.config import RagConfig
from target_app.data import load_corpus, load_eval, validate_eval
from target_app.embedder import HashingEmbedder
from target_app.eval_schema import EvalQuestion
from target_app.evaluate import evaluate_retrieval
from target_app.index import VectorIndex

DOCS = {
    "rate-limits": "The Nimbus API allows 1200 requests per minute on the standard plan.",
    "refunds": "Refunds for one-time charges must be requested within 30 days of payment.",
    "webhooks": "Webhook deliveries are retried 5 times with exponential backoff.",
}


def q(qid: str, question: str, gold: list[str]) -> EvalQuestion:
    return EvalQuestion(
        id=qid, question=question, gold_doc_ids=gold,
        gold_answer="x", kind="single_fact",
    )


def build_index() -> VectorIndex:
    index = VectorIndex(HashingEmbedder(), RagConfig())
    index.build(DOCS)
    return index


def test_load_corpus_uses_filename_stem(tmp_path):
    (tmp_path / "refunds.md").write_text("Refunds text")
    (tmp_path / "notes.txt").write_text("ignored")
    assert load_corpus(tmp_path) == {"refunds": "Refunds text"}


def test_load_eval_roundtrip(tmp_path):
    path = tmp_path / "q.jsonl"
    question = q("q1", "what?", ["refunds"])
    path.write_text(question.model_dump_json() + "\n\n")
    assert load_eval(path) == [question]


def test_validate_eval_flags_unknown_doc_and_duplicate_ids():
    docs = {"a": "text"}
    with pytest.raises(ValueError, match="unknown"):
        validate_eval([q("q1", "?", ["missing"])], docs)
    with pytest.raises(ValueError, match="duplicate"):
        validate_eval([q("q1", "?", ["a"]), q("q1", "?", ["a"])], docs)


def test_perfect_and_failed_retrieval():
    questions = [
        q("q1", "how many requests per minute", ["rate-limits"]),
        q("q2", "how many requests per minute", ["webhooks"]),  # deliberately wrong gold
    ]
    report = evaluate_retrieval(build_index(), questions, k=1)
    assert report.results[0].recall == 1.0
    assert report.results[0].reciprocal_rank == 1.0
    assert report.results[1].recall == 0.0
    assert report.results[1].reciprocal_rank == 0.0
    assert report.recall_at_k == 0.5


def test_mrr_reflects_rank():
    report = evaluate_retrieval(
        build_index(), [q("q1", "how many requests per minute", ["webhooks"])], k=3
    )
    r = report.results[0]
    assert r.recall == 1.0  # retrieved within top 3...
    assert 0 < r.reciprocal_rank < 1.0  # ...but not ranked first
