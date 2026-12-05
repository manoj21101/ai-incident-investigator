from . import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from .config import RagConfig
from .data import load_corpus, load_eval, validate_eval
from .embedder import SentenceTransformerEmbedder
from .evaluate import evaluate_retrieval
from .index import VectorIndex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--knob", required=True)
    parser.add_argument("--values", nargs="+", type=int, required=True)
    parser.add_argument("--corpus", default="data/corpus")
    parser.add_argument("--eval", default="data/eval/questions.jsonl")
    args = parser.parse_args()

    if args.knob not in RagConfig.model_fields:
        raise SystemExit(f"unknown knob '{args.knob}'; choose from {list(RagConfig.model_fields)}")

    base = RagConfig()
    docs = load_corpus(Path(args.corpus))
    questions = load_eval(Path(args.eval))
    validate_eval(questions, docs)
    embedder = SentenceTransformerEmbedder(base.embedding_model, base.embedding_revision)

    def run(cfg: RagConfig):
        index = VectorIndex(embedder, cfg)
        index.build(docs)
        return index.chunk_count, evaluate_retrieval(index, questions)

    _, base_report = run(base)
    print(f"baseline {base.config_hash()}: recall={base_report.recall_at_k:.3f} mrr={base_report.mrr:.3f}")
    print(f"changing only '{args.knob}' (everything else stays at baseline)\n")
    print(f"{args.knob:>14} {'chunks':>7} {'recall':>7} {'mrr':>7} {'d_mrr':>7}")

    rows = []
    for value in args.values:
        try:
            cfg = base.variant(**{args.knob: value})
        except ValidationError:
            print(f"{value:>14}  skipped (invalid config)")
            continue
        n_chunks, rep = run(cfg)
        d_mrr = rep.mrr - base_report.mrr
        print(f"{value:>14} {n_chunks:>7} {rep.recall_at_k:>7.3f} {rep.mrr:>7.3f} {d_mrr:>+7.3f}")
        rows.append({"value": value, "chunks": n_chunks, "config_hash": cfg.config_hash(),
                     "recall": rep.recall_at_k, "mrr": rep.mrr})

    out = Path("runs") / f"sweep_{args.knob}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"baseline_mrr": base_report.mrr, "rows": rows}, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
