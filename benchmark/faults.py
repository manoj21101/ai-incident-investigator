import hashlib
import random

import numpy as np
from dataclasses import dataclass
from collections.abc import Callable

from target_app.config import RagConfig
from target_app.embedder import Embedder
from target_app.eval_schema import EvalQuestion
from target_app.evaluate import RetrievalReport, evaluate_retrieval
from target_app.index import VectorIndex
from target_app.service import RagService

from .schemas import (
    EvidenceLevel,
    FaultType,
    IncidentEvidence,
    MetricSummary,
    Scenario,
    ScenarioLabel,
    Split,
    is_detectable_regression,
    redact,
)

FAULT_TYPES: tuple[FaultType, ...] = (
    "no_fault",
    "red_herring",
    "retrieval_depth",
    "missing_document",
    "embedding_mismatch",
)

# Families that appear only in the test split, to check that investigators (and the L1
# features designed after looking at dev) generalise to mechanisms nobody tuned on.
TEST_ONLY_FAULTS: tuple[FaultType, ...] = ("embedding_drift", "stale_corpus")

# Designed but parked: the chunk-config drift version of stale_index does not
# degrade retrieval on this corpus (see ADR 005), so it is not generated yet.
DEFERRED_FAULTS: tuple[FaultType, ...] = ("stale_index",)

# Ground truth: is something actually broken? (controls are not)
FAULT_IS_INCIDENT: dict[str, bool] = {
    "no_fault": False,
    "red_herring": False,
    "harmless_change": False,
    "retrieval_depth": True,
    "missing_document": True,
    "embedding_mismatch": True,
    "stale_index": True,
    "embedding_drift": True,
    "stale_corpus": True,
}

# Harmless configuration changes stacked on top of a real fault. The investigator sees the
# config difference (in full evidence) but it is not the cause.
CONFOUNDERS: dict[str, dict] = {
    "chunk128": {"chunk_size": 128},
    "chunk256": {"chunk_size": 256},
    "chunk1024": {"chunk_size": 1024},
    "overlap0": {"chunk_overlap": 0},
}


class DriftedEmbedder:
    """The same model at a different revision, simulated as a blend of the healthy vectors and
    an unrelated space. weight 0 is the healthy model; weight 1 is a fully unrelated one.
    Its name looks like a revision pin, as it would in a real deployment."""

    def __init__(self, healthy: Embedder, other: Embedder, weight: float, tag: str):
        self._healthy, self._other, self._w = healthy, other, float(weight)
        base = healthy.name.split("@")[0]
        rev = hashlib.sha256(f"{tag}:{weight}".encode()).hexdigest()[:10]
        self.name = f"{base}@{rev}"

    def embed(self, texts: list[str]) -> np.ndarray:
        v = (1 - self._w) * self._healthy.embed(texts) + self._w * self._other.embed(texts)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (v / norms).astype("float32")


def older_draft(text: str) -> str:
    """An earlier version of a document: only its first paragraph (usually the heading)."""
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    return paragraphs[0] if paragraphs else text


@dataclass(frozen=True)
class World:
    docs: dict[str, str]
    questions: list[EvalQuestion]
    healthy_embedder: Embedder
    wrong_embedder: Embedder
    baseline_config: RagConfig
    baseline_service: RagService
    baseline_report: RetrievalReport
    make_wrong: Callable[[str], Embedder] | None = None  # builds other wrong embedders by salt


@dataclass(frozen=True)
class Injection:
    service: RagService
    root_cause: str
    fix_hint: str


def build_service(
    docs: dict[str, str],
    build_config: RagConfig,
    serving_config: RagConfig,
    build_embedder: Embedder,
    query_embedder: Embedder,
) -> RagService:
    index = VectorIndex(build_embedder, build_config)
    index.build(docs)
    return RagService(index, serving_config, query_embedder)


def make_world(
    docs: dict[str, str],
    questions: list[EvalQuestion],
    healthy_embedder: Embedder,
    wrong_embedder: Embedder,
    baseline_config: RagConfig | None = None,
    make_wrong: Callable[[str], Embedder] | None = None,
) -> World:
    cfg = baseline_config or RagConfig()
    service = build_service(docs, cfg, cfg, healthy_embedder, healthy_embedder)
    report = evaluate_retrieval(service, questions)
    return World(docs, questions, healthy_embedder, wrong_embedder, cfg, service, report, make_wrong)


def _describe(changes: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(changes.items()))


def inject(
    fault_type: FaultType,
    world: World,
    seed: int = 0,
    params: dict | None = None,
    confounder: str | None = None,
) -> Injection:
    params = dict(params or {})
    docs = world.docs
    healthy, wrong = world.healthy_embedder, world.wrong_embedder
    base0 = world.baseline_config
    if confounder is not None and confounder not in CONFOUNDERS:
        raise ValueError(f"unknown confounder: {confounder}")
    base = base0.variant(**CONFOUNDERS[confounder]) if confounder else base0
    note = (f" A harmless confounder was also applied: {_describe(CONFOUNDERS[confounder])}."
            if confounder else "")

    if fault_type == "no_fault":
        return Injection(build_service(docs, base, base, healthy, healthy),
                         "No fault injected; the system is healthy." + note, "No action needed.")

    if fault_type == "red_herring":
        cfg = base.variant(chunk_size=128)
        return Injection(
            build_service(docs, cfg, cfg, healthy, healthy),
            f"No real fault: chunk_size was changed from {base0.chunk_size} to 128, "
            "which does not meaningfully degrade retrieval.", "No action needed.")

    if fault_type == "harmless_change":
        cfg = base.variant(**params)
        return Injection(
            build_service(docs, cfg, cfg, healthy, healthy),
            f"No real fault: the configuration was changed ({_describe(params)}), which does "
            "not meaningfully degrade retrieval." + note, "No action needed.")

    if fault_type == "retrieval_depth":
        k = int(params.get("top_k", 1))
        serving = base.variant(top_k=k)
        return Injection(build_service(docs, base, serving, healthy, healthy),
                         f"Serving top_k was lowered from {base0.top_k} to {k}." + note,
                         f"Restore top_k to {base0.top_k}.")

    if fault_type == "missing_document":
        n = int(params.get("n_missing", 2))
        rng = random.Random(seed)
        gone = sorted(rng.sample(sorted(docs), n))
        kept = {k: v for k, v in docs.items() if k not in gone}
        return Injection(build_service(kept, base, base, healthy, healthy),
                         f"Documents {gone} are missing from the index." + note,
                         f"Rebuild the index including {gone}.")

    if fault_type == "embedding_mismatch":
        salt = params.get("wrong_salt")
        if salt is None:
            query_embedder = wrong
        elif world.make_wrong is None:
            raise ValueError("this world cannot build alternative wrong embedders")
        else:
            query_embedder = world.make_wrong(str(salt))
        return Injection(
            build_service(docs, base, base, healthy, query_embedder),
            f"Queries are embedded with '{query_embedder.name}' but the index was built with "
            f"'{healthy.name}'." + note, f"Embed queries with '{healthy.name}'.")

    if fault_type == "embedding_drift":
        if world.make_wrong is None:
            raise ValueError("this world cannot build alternative wrong embedders")
        salt, weight = str(params.get("salt", "d")), float(params.get("weight", 0.8))
        query_embedder = DriftedEmbedder(healthy, world.make_wrong(salt), weight, salt)
        return Injection(
            build_service(docs, base, base, healthy, query_embedder),
            f"Queries are embedded with a different revision '{query_embedder.name}' of the "
            f"model the index was built with ('{healthy.name}')." + note,
            f"Pin the query embedder to '{healthy.name}'.")

    if fault_type == "stale_corpus":
        n = int(params.get("n_stale", 5))
        stale = sorted(random.Random(seed).sample(sorted(docs), n))
        old = {k: (older_draft(v) if k in stale else v) for k, v in docs.items()}
        return Injection(
            build_service(old, base, base, healthy, healthy),
            f"The index was built from an older corpus snapshot in which {stale} were early "
            "drafts." + note, "Re-ingest the current corpus and rebuild the index.")

    if fault_type == "stale_index":
        stale = base.variant(chunk_size=64, chunk_overlap=0)
        return Injection(
            build_service(docs, stale, base, healthy, healthy),
            "The index was built with chunk_size=64, overlap=0 but the service is "
            f"configured for chunk_size={base.chunk_size}, overlap={base.chunk_overlap}." + note,
            "Rebuild the index from the current serving config.")

    raise ValueError(f"unknown fault type: {fault_type}")


def recipe_key(
    fault_type: str,
    seed: int = 0,
    params: dict | None = None,
    confounder: str | None = None,
    level: str = "full",
) -> str:
    """Canonical text of a scenario recipe. For a plain full-evidence scenario it equals the
    text used before parameters existed, so earlier ids (and recordings) stay valid."""
    parts = [fault_type, str(seed)]
    parts += [f"{k}={v}" for k, v in sorted((params or {}).items())]
    if confounder:
        parts.append(f"confounder={confounder}")
    if level != "full":
        parts.append(level)
    return ":".join(parts)


def scenario_id(
    fault_type: str,
    seed: int = 0,
    level: str = "full",
    params: dict | None = None,
    confounder: str | None = None,
) -> str:
    key = recipe_key(fault_type, seed, params, confounder, level)
    return "inc-" + hashlib.sha256(key.encode()).hexdigest()[:8]


def summarize_report(report: RetrievalReport) -> MetricSummary:
    """Metric summary of one eval run (shared by the generator and the live demo)."""
    scores = [r.top_score for r in report.results]
    return MetricSummary(
        k=report.k,
        recall_at_k=round(report.recall_at_k, 6),
        mrr=round(report.mrr, 6),
        mean_top_score=round(sum(scores) / len(scores), 6),
    )


def _build(fault_type, world, seed, params, confounder) -> tuple[ScenarioLabel, IncidentEvidence]:
    injection = inject(fault_type, world, seed, params, confounder)
    service = injection.service
    report = evaluate_retrieval(service, world.questions)
    baseline, observed = summarize_report(world.baseline_report), summarize_report(report)
    evidence = IncidentEvidence(
        serving_config=service.config.model_dump(),
        serving_config_hash=service.config.config_hash(),
        serving_index_hash=service.config.index_hash(),
        query_embedder_name=service.query_embedder.name,
        index_manifest=service.manifest,
        baseline_config=world.baseline_config.model_dump(),
        baseline_manifest=world.baseline_service.manifest,
        baseline_metrics=baseline,
        observed_metrics=observed,
        delta_recall=round(observed.recall_at_k - baseline.recall_at_k, 6),
        delta_mrr=round(observed.mrr - baseline.mrr, 6),
        question_results=report.results,
    )
    label = ScenarioLabel(
        fault_type=fault_type,
        is_incident=FAULT_IS_INCIDENT[fault_type],
        crosses_threshold=is_detectable_regression(baseline, observed),
        root_cause=injection.root_cause,
        fix_hint=injection.fix_hint,
        seed=seed,
        params=dict(params or {}),
        confounder=confounder,
    )
    return label, evidence


def build_scenarios(
    fault_type: FaultType,
    world: World,
    seed: int = 0,
    params: dict | None = None,
    confounder: str | None = None,
    levels: tuple[str, ...] = ("full",),
    split: Split = "dev",
) -> list[Scenario]:
    """One injection, one scenario per evidence level (the injection is built only once)."""
    label, evidence = _build(fault_type, world, seed, params, confounder)
    return [
        Scenario(scenario_id=scenario_id(fault_type, seed, level, params, confounder),
                 label=label, evidence=redact(evidence, level),
                 evidence_level=level, split=split)
        for level in levels
    ]


def build_scenario(
    fault_type: FaultType,
    world: World,
    seed: int = 0,
    level: EvidenceLevel = "full",
    params: dict | None = None,
    confounder: str | None = None,
    split: Split = "dev",
) -> Scenario:
    return build_scenarios(fault_type, world, seed, params, confounder, (level,), split)[0]
