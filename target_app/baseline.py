from . import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
from pathlib import Path

from .config import RagConfig
from .data import load_corpus, load_eval, validate_eval
from .embedder import SentenceTransformerEmbedder
from .evaluate import evaluate_retrieval
from .index import VectorIndex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus")
    parser.add_argument("--eval", default="data/eval/questions.jsonl")
    parser.add_argument("--out", default="runs/baseline.json")
    args = parser.parse_args()

    config = RagConfig()
    docs = load_corpus(Path(args.corpus))
    questions = load_eval(Path(args.eval))
    validate_eval(questions, docs)

    embedder = SentenceTransformerEmbedder(config.embedding_model, config.embedding_revision)
    index = VectorIndex(embedder, config)
    index.build(docs)
    report = evaluate_retrieval(index, questions)

    print(f"config {report.config_hash}: chunk_size={config.chunk_size} "
          f"overlap={config.chunk_overlap} top_k={report.k}")
    print(f"{len(docs)} docs -> {index.chunk_count} chunks, {report.n_questions} questions")
    print(f"recall@{report.k} = {report.recall_at_k:.3f}   MRR = {report.mrr:.3f}")
    for r in report.results:
        if r.recall < 1.0:
            print(f"  MISS {r.question_id}: gold={r.gold_doc_ids} got={r.retrieved_doc_ids}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2))
    print(f"report written to {out}")


if __name__ == "__main__":
    main()
