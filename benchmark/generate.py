from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
from pathlib import Path

from target_app.config import RagConfig
from target_app.data import load_corpus, load_eval, validate_eval
from target_app.embedder import HashingEmbedder, SentenceTransformerEmbedder

from .faults import build_scenarios, make_world
from .grid import all_recipes, assign_splits, base_recipes
from .schemas import EVIDENCE_LEVELS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate labelled incident bundles")
    parser.add_argument("--corpus", default="data/corpus")
    parser.add_argument("--eval", default="data/eval/questions.jsonl")
    parser.add_argument("--out", default="benchmark/scenarios")
    parser.add_argument("--levels", nargs="+", choices=EVIDENCE_LEVELS, default=list(EVIDENCE_LEVELS),
                        help="evidence levels to generate (default: all)")
    parser.add_argument("--grid", choices=["base", "full"], default="full",
                        help="base = the original five incidents; full = plus the grid")
    parser.add_argument("--strict", action="store_true",
                        help="exit with an error if any recipe is excluded by ADR 004")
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
        make_wrong = lambda salt: HashingEmbedder(salt=salt)  # noqa: E731
    else:
        healthy = SentenceTransformerEmbedder(cfg.embedding_model, cfg.embedding_revision)
        dim = healthy.embed(["probe"]).shape[1]
        wrong = HashingEmbedder(dim=dim)  # same dimension, unrelated vector space
        make_wrong = lambda salt: HashingEmbedder(dim=dim, salt=salt)  # noqa: E731
    world = make_world(docs, questions, healthy, wrong, cfg, make_wrong)

    everything = all_recipes()
    splits = assign_splits(everything)  # always over the full list, so subsets cannot change it
    recipes = base_recipes() if args.grid == "base" else everything

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("inc-*.json"):
        old.unlink()

    base = world.baseline_report
    print(f"baseline {cfg.config_hash()}: recall={base.recall_at_k:.3f} mrr={base.mrr:.3f} "
          f"({len(docs)} docs, {len(questions)} questions)\n")
    print(f"{'id':<13} {'fault':<19} {'level':<13} {'split':<5} {'variant':<26} {'recall':>6} "
          f"{'mrr':>6} {'d_recall':>8} {'d_mrr':>7} {'crosses':>7} {'incident':>8}  status")

    written, excluded, ids = 0, [], set()
    for recipe in recipes:
        built = build_scenarios(recipe.fault_type, world, recipe.seed, recipe.params_dict,
                                recipe.confounder, tuple(args.levels), splits[recipe.key()])
        label = built[0].label
        valid = label.crosses_threshold == label.is_incident
        if not valid:
            excluded.append(recipe)
        for s in built:
            assert s.scenario_id not in ids, f"id collision: {s.scenario_id}"
            ids.add(s.scenario_id)
            ev = s.evidence
            if valid:
                (out / f"{s.scenario_id}.json").write_text(s.model_dump_json(indent=2))
                written += 1
            print(f"{s.scenario_id:<13} {s.label.fault_type:<19} {s.evidence_level:<13} {s.split:<5} "
                  f"{recipe.describe():<26} {ev.observed_metrics.recall_at_k:>6.3f} "
                  f"{ev.observed_metrics.mrr:>6.3f} {ev.delta_recall:>+8.3f} {ev.delta_mrr:>+7.3f} "
                  f"{str(label.crosses_threshold):>7} {str(label.is_incident):>8}  "
                  f"{'ok' if valid else 'EXCLUDED'}")

    n_test = sum(1 for r in recipes if splits[r.key()] == "test" and r not in excluded)
    kept = len(recipes) - len(excluded)
    print(f"\nwrote {written} scenarios ({kept} incidents x {len(args.levels)} levels; "
          f"{kept - n_test} dev incidents, {n_test} test incidents) to {out}/")
    if excluded:
        print(f"EXCLUDED {len(excluded)} recipe(s) that violate ADR 004 (a fault must cross the "
              "threshold, a control must not). They were not written. Redesign them; do not "
              "move the threshold:")
        for r in excluded:
            print(f"  - {r.fault_type} {r.describe()}")
    return 1 if (excluded and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
