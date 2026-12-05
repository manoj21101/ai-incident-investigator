from dataclasses import dataclass

from .faults import FAULT_IS_INCIDENT, FAULT_TYPES, recipe_key


@dataclass(frozen=True)
class Recipe:
    """The level-independent identity of one incident."""

    fault_type: str
    seed: int = 0
    params: tuple = ()  # sorted (name, value) pairs, so the recipe is hashable
    confounder: str | None = None

    @property
    def params_dict(self) -> dict:
        return dict(self.params)

    def key(self, level: str = "full") -> str:
        return recipe_key(self.fault_type, self.seed, self.params_dict, self.confounder, level)

    def describe(self) -> str:
        parts = [f"{k}={v}" for k, v in self.params]
        if self.seed:
            parts.append(f"seed={self.seed}")
        if self.confounder:
            parts.append(f"+{self.confounder}")
        return " ".join(parts) or "-"


def R(fault_type: str, seed: int = 0, confounder: str | None = None, **params) -> Recipe:
    return Recipe(fault_type, seed, tuple(sorted(params.items())), confounder)


def base_recipes() -> list[Recipe]:
    return [R(f) for f in FAULT_TYPES]


def grid_recipes() -> list[Recipe]:
    recipes = [
        # more retrieval-depth levels
        R("retrieval_depth", top_k=2),
        R("retrieval_depth", top_k=3),
        # different documents missing, and three missing instead of two
        *[R("missing_document", seed=s) for s in (1, 2, 3)],
        *[R("missing_document", seed=s, n_missing=3) for s in (0, 1)],
        # other wrong embedders
        R("embedding_mismatch", wrong_salt="b"),
        R("embedding_mismatch", wrong_salt="c"),
        # a real fault with a harmless config change stacked on top
        R("retrieval_depth", confounder="chunk128"),
        R("retrieval_depth", confounder="chunk256"),
        R("retrieval_depth", confounder="chunk128", top_k=2),
        R("missing_document", confounder="chunk128"),
        R("missing_document", confounder="chunk256"),
        R("missing_document", seed=1, confounder="chunk128"),
        R("embedding_mismatch", confounder="chunk128"),
        # harmless changes: must be diagnosed as no incident
        R("harmless_change", top_k=8),
        R("harmless_change", top_k=10),
        R("harmless_change", chunk_size=256),
        R("harmless_change", chunk_size=1024),
        R("harmless_change", chunk_overlap=0),
    ]
    return recipes


def v2_recipes() -> list[Recipe]:
    """The benchmark v2 grid whose dev/test split is frozen (dev results were tuned on it)."""
    return base_recipes() + grid_recipes()


def held_out_recipes() -> list[Recipe]:
    """Step 2: test-only incidents. Never in dev, never tuned on. Each was probed against the
    real embedder first so it lands on the right side of the ADR 004 threshold; the generator
    still checks and excludes any that do not. Aim: 6 incidents per family in test."""
    return [
        # retrieval_depth: new confounders and depths (test had 2)
        R("retrieval_depth", confounder="overlap0"),
        R("retrieval_depth", confounder="overlap0", top_k=2),
        R("retrieval_depth", confounder="chunk1024"),
        R("retrieval_depth", confounder="chunk256", top_k=3),
        # missing_document: new seeds, sizes and confounders (test had 3)
        R("missing_document", seed=7, confounder="chunk1024"),
        R("missing_document", seed=5, confounder="chunk256", n_missing=3),
        R("missing_document", seed=8, confounder="overlap0", n_missing=4),
        # embedding_mismatch: new unrelated embedders, two with confounders (test had 1)
        R("embedding_mismatch", wrong_salt="d"),
        R("embedding_mismatch", wrong_salt="e"),
        R("embedding_mismatch", wrong_salt="f"),
        R("embedding_mismatch", confounder="chunk1024", wrong_salt="g"),
        R("embedding_mismatch", confounder="overlap0", wrong_salt="h"),
        # controls: new harmless changes (test had 2)
        R("harmless_change", top_k=7),
        R("harmless_change", chunk_overlap=32),
        R("harmless_change", chunk_size=768),
        R("harmless_change", chunk_overlap=0, chunk_size=384),
        # UNSEEN family 1: same model, different revision (truth: embedding_mismatch)
        R("embedding_drift", salt="e", weight=0.75),
        R("embedding_drift", salt="g", weight=0.75),
        R("embedding_drift", salt="d", weight=0.8),
        R("embedding_drift", salt="h", weight=0.8),
        R("embedding_drift", salt="f", weight=0.85),
        R("embedding_drift", salt="g", weight=0.9),
        # UNSEEN family 2: index built from an older corpus snapshot (truth: stale_index)
        R("stale_corpus", seed=2, n_stale=4),
        R("stale_corpus", seed=8, n_stale=4),
        R("stale_corpus", seed=3, n_stale=5),
        R("stale_corpus", seed=6, n_stale=5),
        R("stale_corpus", seed=5, n_stale=6),
        R("stale_corpus", seed=9, n_stale=6),
    ]


def all_recipes() -> list[Recipe]:
    recipes = v2_recipes() + held_out_recipes()
    keys = [r.key() for r in recipes]
    assert len(keys) == len(set(keys)), "duplicate recipes in the grid"
    return recipes


def assign_splits(recipes: list[Recipe]) -> dict[str, str]:
    """Stratified dev/test split per incident (level-independent), deterministic.
    Controls form one group so the test split contains some. Roughly a third is test."""
    groups: dict[str, list[Recipe]] = {}
    for r in recipes:
        group = r.fault_type if FAULT_IS_INCIDENT[r.fault_type] else "control"
        groups.setdefault(group, []).append(r)
    splits: dict[str, str] = {}
    for items in groups.values():
        items = sorted(items, key=lambda r: r.key())
        for i, r in enumerate(items):
            is_test = i % 3 == 2 or (len(items) == 2 and i == 1)
            splits[r.key()] = "test" if is_test else "dev"
    return splits


def split_map() -> dict[str, str]:
    """Splits for every recipe. The v2 grid keeps the split it was assigned before step 2
    (adding recipes must never move one between dev and test); extensions are always test."""
    splits = assign_splits(v2_recipes())
    for r in held_out_recipes():
        splits[r.key()] = "test"
    return splits
