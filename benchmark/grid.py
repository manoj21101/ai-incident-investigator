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


def all_recipes() -> list[Recipe]:
    recipes = base_recipes() + grid_recipes()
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
