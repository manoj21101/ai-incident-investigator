from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
from pathlib import Path

from target_app.config import RagConfig
from target_app.data import load_corpus, load_eval, validate_eval
from target_app.embedder import HashingEmbedder, SentenceTransformerEmbedder
from target_app.evaluate import evaluate_retrieval

from .faults import build_service, make_world
from .schemas import MetricSummary, is_detectable_regression

# (chunk_size, chunk_overlap) pairs an "old" index might plausibly have been built with
CANDIDATES = [
    (64, 0), (64, 16), (64, 32), (64, 48), (64, 56),
    (96, 0), (96, 48), (128, 0), (128, 32), (256, 0),
]


def _summary(report) -> MetricSummary:
    return MetricSummary(k=report.k, recall_at_k=report.recall_at_k, mrr=report.mrr,
                         mean_top_score=0.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Which stale-index configs really hurt?")
    parser.add_argument("--corpus", default="data/corpus")
    parser.add_argument("--eval", default="data/eval/questions.jsonl")
    parser.add_argument("--fake-embedder", action="store_true")
    args = parser.parse_args(argv)

    base = RagConfig()
    docs = load_corpus(Path(args.corpus))
    questions = load_eval(Path(args.eval))
    validate_eval(questions, docs)
    if args.fake_embedder:
        healthy, wrong = HashingEmbedder(), HashingEmbedder(salt="other")
    else:
        healthy = SentenceTransformerEmbedder(base.embedding_model, base.embedding_revision)
        wrong = healthy  # unused here
    world = make_world(docs, questions, healthy, wrong, base)
    baseline = _summary(world.baseline_report)

    print(f"serving config stays at chunk_size={base.chunk_size} overlap={base.chunk_overlap}; "
          f"baseline recall={baseline.recall_at_k:.3f} mrr={baseline.mrr:.3f}\n")
    print(f"{'index built with':<18} {'chunks':>7} {'recall':>7} {'mrr':>7} "
          f"{'d_recall':>9} {'d_mrr':>7}  crosses")
    for size, overlap in CANDIDATES:
        stale = base.variant(chunk_size=size, chunk_overlap=overlap)
        service = build_service(docs, stale, base, healthy, healthy)
        observed = _summary(evaluate_retrieval(service, questions))
        crosses = is_detectable_regression(baseline, observed)
        print(f"{f'{size}/{overlap}':<18} {service.chunk_count:>7} {observed.recall_at_k:>7.3f} "
              f"{observed.mrr:>7.3f} {observed.recall_at_k - baseline.recall_at_k:>+9.3f} "
              f"{observed.mrr - baseline.mrr:>+7.3f}  {crosses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
