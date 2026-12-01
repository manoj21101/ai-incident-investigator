import hashlib
import random
from dataclasses import dataclass

from target_app.config import RagConfig
from target_app.embedder import Embedder
from target_app.eval_schema import EvalQuestion
from target_app.evaluate import RetrievalReport, evaluate_retrieval
from target_app.index import VectorIndex
from target_app.service import RagService

from .schemas import (
    FaultType,
    IncidentEvidence,
    MetricSummary,
    Scenario,
    ScenarioLabel,
    is_detectable_regression,
)

FAULT_TYPES: tuple[FaultType, ...] = (
    "no_fault",
    "red_herring",
    "retrieval_depth",
    "missing_document",
    "embedding_mismatch",
)

# Designed but parked: the chunk-config drift version of stale_index does not
# degrade retrieval on this corpus (see ADR 005), so it is not generated yet.
DEFERRED_FAULTS: tuple[FaultType, ...] = ("stale_index",)

# Ground truth: is something actually broken? (controls are not)
FAULT_IS_INCIDENT: dict[str, bool] = {
    "no_fault": False,
    "red_herring": False,
    "retrieval_depth": True,
    "missing_document": True,
    "embedding_mismatch": True,
    "stale_index": True,
}


@dataclass(frozen=True)
class World:
    docs: dict[str, str]
    questions: list[EvalQuestion]
    healthy_embedder: Embedder
    wrong_embedder: Embedder
    baseline_config: RagConfig
    baseline_service: RagService
    baseline_report: RetrievalReport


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
) -> World:
    cfg = baseline_config or RagConfig()
    service = build_service(docs, cfg, cfg, healthy_embedder, healthy_embedder)
    report = evaluate_retrieval(service, questions)
    return World(docs, questions, healthy_embedder, wrong_embedder, cfg, service, report)


def inject(fault_type: FaultType, world: World, seed: int = 0) -> Injection:
    base, docs = world.baseline_config, world.docs
    healthy, wrong = world.healthy_embedder, world.wrong_embedder

    if fault_type == "no_fault":
        return Injection(
            build_service(docs, base, base, healthy, healthy),
            "No fault injected; the system is healthy.",
            "No action needed.",
        )

    if fault_type == "red_herring":
        cfg = base.variant(chunk_size=128)
        return Injection(
            build_service(docs, cfg, cfg, healthy, healthy),
            f"No real fault: chunk_size was changed from {base.chunk_size} to 128, "
            "which does not meaningfully degrade retrieval.",
            "No action needed.",
        )

    if fault_type == "retrieval_depth":
        serving = base.variant(top_k=1)
        return Injection(
            build_service(docs, base, serving, healthy, healthy),
            f"Serving top_k was lowered from {base.top_k} to 1.",
            f"Restore top_k to {base.top_k}.",
        )

    if fault_type == "missing_document":
        rng = random.Random(seed)
        gone = sorted(rng.sample(sorted(docs), 2))
        kept = {k: v for k, v in docs.items() if k not in gone}
        return Injection(
            build_service(kept, base, base, healthy, healthy),
            f"Documents {gone} are missing from the index.",
            f"Rebuild the index including {gone}.",
        )

    if fault_type == "embedding_mismatch":
        return Injection(
            build_service(docs, base, base, healthy, wrong),
            f"Queries are embedded with '{wrong.name}' but the index was built with "
            f"'{healthy.name}'.",
            f"Embed queries with '{healthy.name}'.",
        )

    if fault_type == "stale_index":
        stale = base.variant(chunk_size=64, chunk_overlap=0)
        return Injection(
            build_service(docs, stale, base, healthy, healthy),
            "The index was built with chunk_size=64, overlap=0 but the service is "
            f"configured for chunk_size={base.chunk_size}, overlap={base.chunk_overlap}.",
            "Rebuild the index from the current serving config.",
        )

    raise ValueError(f"unknown fault type: {fault_type}")


def scenario_id(fault_type: str, seed: int) -> str:
    digest = hashlib.sha256(f"{fault_type}:{seed}".encode()).hexdigest()[:8]
    return f"inc-{digest}"


def _summary(report: RetrievalReport) -> MetricSummary:
    scores = [r.top_score for r in report.results]
    return MetricSummary(
        k=report.k,
        recall_at_k=round(report.recall_at_k, 6),
        mrr=round(report.mrr, 6),
        mean_top_score=round(sum(scores) / len(scores), 6),
    )


def build_scenario(fault_type: FaultType, world: World, seed: int = 0) -> Scenario:
    injection = inject(fault_type, world, seed)
    service = injection.service
    report = evaluate_retrieval(service, world.questions)
    baseline, observed = _summary(world.baseline_report), _summary(report)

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
    )
    return Scenario(scenario_id=scenario_id(fault_type, seed), label=label, evidence=evidence)