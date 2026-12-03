from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
from pathlib import Path

from target_app.config import RagConfig
from target_app.data import load_corpus, load_eval, validate_eval
from target_app.embedder import HashingEmbedder, SentenceTransformerEmbedder

from .faults import FAULT_TYPES, build_scenario, make_world
from .schemas import EVIDENCE_LEVELS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate labelled incident bundles")
    parser.add_argument("--corpus", default="data/corpus")
    parser.add_argument("--eval", default="data/eval/questions.jsonl")
    parser.add_argument("--out", default="benchmark/scenarios")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--levels", nargs="+", choices=EVIDENCE_LEVELS, default=list(EVIDENCE_LEVELS),
                        help="evidence levels to generate (default: all)")
    parser.add_argument(
        "--fake-embedder",
        action="store_true",
        help="use the hashing test embedder (fast; no model download; numbers not meaningful)",
    )
    args = parser.parse_args(argv)

    cfg = RagConfig()
    docs = load_corpus(Path(args.corpus))
    questions = load_eval(Path(args.eval))
    validate_eval(questions, docs)

    if args.fake_embedder:
        healthy, wrong = HashingEmbedder(), HashingEmbedder(salt="other")
    else:
        healthy = SentenceTransformerEmbedder(cfg.embedding_model, cfg.embedding_revision)
        dim = healthy.embed(["probe"]).shape[1]
        wrong = HashingEmbedder(dim=dim)  # same dimension, unrelated vector space
    world = make_world(docs, questions, healthy, wrong, cfg)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("inc-*.json"):
        old.unlink()

    base = world.baseline_report
    print(f"baseline {cfg.config_hash()}: recall={base.recall_at_k:.3f} mrr={base.mrr:.3f} "
          f"({len(docs)} docs, {len(questions)} questions)\n")
    print(f"{'id':<13} {'fault':<19} {'level':<13} {'recall':>6} {'mrr':>6} {'d_recall':>8} {'d_mrr':>7} "
          f"{'crosses':>8} {'expected':>9}  status")

    problems, written = 0, 0
    for fault in FAULT_TYPES:
        for level in args.levels:
            s = build_scenario(fault, world, seed=args.seed, level=level)
            (out / f"{s.scenario_id}.json").write_text(s.model_dump_json(indent=2))
            written += 1
            ev, label = s.evidence, s.label
            ok = label.crosses_threshold == label.is_incident
            problems += not ok
            print(f"{s.scenario_id:<13} {fault:<19} {level:<13} {ev.observed_metrics.recall_at_k:>6.3f} "
                  f"{ev.observed_metrics.mrr:>6.3f} {ev.delta_recall:>+8.3f} {ev.delta_mrr:>+7.3f} "
                  f"{str(label.crosses_threshold):>8} {str(label.is_incident):>9}  "
                  f"{'ok' if ok else 'CHECK'}")

    print(f"\nwrote {written} scenarios to {out}/")
    if problems:
        print(f"{problems} scenario(s) violate ADR 004: a fault must cross the threshold, "
              "a control must not. Redesign the scenario; do not move the threshold.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
