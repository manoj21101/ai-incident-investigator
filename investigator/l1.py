"""L1: deterministic measurements over the evidence. Numbers only, never conclusions.

Design rules (enforced by tests/test_l1.py):
- Every value is computed from IncidentEvidence alone; nothing reads the scenario label.
- Each measurement is a plain number (or count), with the baseline value next to it when the
  evidence contains one. When it does not, the baseline is None and the text says so; we do not
  invent a baseline the system would not have.
- No field name, value or rendered word names or hints at a cause (no label words, no
  "suggests"). The LLM, or the rules_only classifier, must do the reasoning.
- Everything in the metrics_only block works at metrics_only. The config/manifest block is
  None there, because those fields are withheld from the data itself.

Why there are no per-question baseline values: the evidence carries only the baseline's summary
metrics. Adding baseline per-question results would change the scenario files and break the
frozen test hash, so L1 works with what a team would see on an incident ticket today.
"""
from statistics import median

from pydantic import BaseModel

from benchmark.schemas import IncidentEvidence


class Measure(BaseModel):
    observed: float
    baseline: float | None = None  # None: the evidence holds no baseline value for this

    @property
    def delta(self) -> float | None:
        return None if self.baseline is None else round(self.observed - self.baseline, 6)


class ConfigChange(BaseModel):
    field: str
    baseline: str
    observed: str


class ManifestFindings(BaseModel):
    """Only at full evidence."""

    config_changes: list[ConfigChange]
    documents_in_baseline_index: int
    documents_in_serving_index: int
    documents_only_in_baseline_index: int
    documents_with_changed_chunk_count: int
    chunks: Measure
    query_and_index_encoder_names_equal: bool


class Findings(BaseModel):
    # summary metrics (baseline values come from the evidence)
    recall_at_k: Measure
    mrr: Measure
    mean_top_score: Measure
    configured_k: int  # baseline k; at metrics_only the observed k is hidden
    # per-question behaviour (no baseline exists in the evidence)
    questions: int
    questions_with_recall_below_1: int
    distinct_documents_per_query_min: int
    distinct_documents_per_query_median: float
    distinct_documents_per_query_max: int
    top_score_min: float
    top_score_median: float
    # gold-document coverage across ALL queries' result lists
    gold_documents: int
    gold_documents_in_no_result_list: int
    gold_documents_missed_for_own_question_but_returned_for_another: int
    failed_questions_whose_missed_gold_is_in_no_result_list: int
    distinct_documents_returned_overall: int
    # only when the evidence includes configs and manifests
    manifest: ManifestFindings | None = None


def _round(x: float) -> float:
    return round(float(x), 6)


def _manifest(ev: IncidentEvidence) -> ManifestFindings | None:
    if ev.index_manifest is None or ev.baseline_manifest is None or ev.serving_config is None \
            or ev.baseline_config is None:
        return None
    idx, base = ev.index_manifest, ev.baseline_manifest
    changes = [ConfigChange(field=k, baseline=str(ev.baseline_config.get(k)),
                            observed=str(ev.serving_config.get(k)))
               for k in sorted(set(ev.baseline_config) | set(ev.serving_config))
               if ev.baseline_config.get(k) != ev.serving_config.get(k)]
    shared = set(idx.doc_ids) & set(base.doc_ids)
    return ManifestFindings(
        config_changes=changes,
        documents_in_baseline_index=len(base.doc_ids),
        documents_in_serving_index=len(idx.doc_ids),
        documents_only_in_baseline_index=len(set(base.doc_ids) - set(idx.doc_ids)),
        documents_with_changed_chunk_count=sum(
            idx.chunks_per_doc.get(d) != base.chunks_per_doc.get(d) for d in shared),
        chunks=Measure(observed=idx.chunk_count, baseline=base.chunk_count),
        query_and_index_encoder_names_equal=(ev.query_embedder_name == idx.embedder_name),
    )


def measure(ev: IncidentEvidence) -> Findings:
    rs = ev.question_results
    if not rs:
        raise ValueError("evidence has no question results")
    b, o = ev.baseline_metrics, ev.observed_metrics
    counts = [len(r.retrieved_doc_ids) for r in rs]
    tops = [r.top_score for r in rs]
    returned = {d for r in rs for d in r.retrieved_doc_ids}
    gold = {g for r in rs for g in r.gold_doc_ids}
    unseen = gold - returned
    missed_own = {g for r in rs for g in r.gold_doc_ids if g not in r.retrieved_doc_ids}
    failed = [r for r in rs if r.recall < 1]
    return Findings(
        recall_at_k=Measure(observed=o.recall_at_k, baseline=b.recall_at_k),
        mrr=Measure(observed=o.mrr, baseline=b.mrr),
        mean_top_score=Measure(observed=o.mean_top_score, baseline=b.mean_top_score),
        configured_k=b.k,
        questions=len(rs),
        questions_with_recall_below_1=len(failed),
        distinct_documents_per_query_min=min(counts),
        distinct_documents_per_query_median=_round(median(counts)),
        distinct_documents_per_query_max=max(counts),
        top_score_min=_round(min(tops)),
        top_score_median=_round(median(tops)),
        gold_documents=len(gold),
        gold_documents_in_no_result_list=len(unseen),
        gold_documents_missed_for_own_question_but_returned_for_another=len(missed_own & returned),
        failed_questions_whose_missed_gold_is_in_no_result_list=sum(
            all(g in unseen for g in r.gold_doc_ids if g not in r.retrieved_doc_ids) for r in failed),
        distinct_documents_returned_overall=len(returned),
        manifest=_manifest(ev),
    )


def _m(name: str, m: Measure) -> str:
    if m.baseline is None:
        return f"{name}: {m.observed:.3f} (no baseline value in the evidence)"
    return f"{name}: {m.observed:.3f} (baseline {m.baseline:.3f}, change {m.delta:+.3f})"


def render_findings(f: Findings) -> str:
    """Deterministic text block for a prompt. Measurements only."""
    lines = [
        "COMPUTED MEASUREMENTS (deterministic, from the evidence above; no interpretation)",
        _m("recall@k", f.recall_at_k),
        _m("mrr", f.mrr),
        _m("mean top score", f.mean_top_score),
        f"configured k (baseline): {f.configured_k}",
        f"questions: {f.questions}, with recall below 1: {f.questions_with_recall_below_1}",
        f"distinct documents per query result list: min {f.distinct_documents_per_query_min}, "
        f"median {f.distinct_documents_per_query_median:g}, max {f.distinct_documents_per_query_max}",
        f"top score per query: min {f.top_score_min:.3f}, median {f.top_score_median:.3f}",
        f"gold documents: {f.gold_documents}; in no query's result list: "
        f"{f.gold_documents_in_no_result_list}; missed for their own question but returned for "
        f"another query: {f.gold_documents_missed_for_own_question_but_returned_for_another}",
        f"questions with recall below 1 whose missed gold documents are in no result list: "
        f"{f.failed_questions_whose_missed_gold_is_in_no_result_list}",
        f"distinct documents returned across all queries: {f.distinct_documents_returned_overall}",
    ]
    m = f.manifest
    if m is None:
        lines.append("config and index manifest measurements: not available at this evidence level")
    else:
        changed = ", ".join(f"{c.field} {c.baseline} -> {c.observed}" for c in m.config_changes) or "none"
        lines += [
            f"config fields changed versus baseline: {changed}",
            f"documents in index: {m.documents_in_serving_index} (baseline "
            f"{m.documents_in_baseline_index}); only in baseline index: "
            f"{m.documents_only_in_baseline_index}; with a changed chunk count: "
            f"{m.documents_with_changed_chunk_count}",
            _m("chunks in index", m.chunks),
            f"query encoder name equals index encoder name: "
            f"{'yes' if m.query_and_index_encoder_names_equal else 'no'}",
        ]
    return "\n".join(lines)
