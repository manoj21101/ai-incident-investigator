from benchmark.schemas import IncidentEvidence
from target_app.index import IndexManifest

FENCE_OPEN = "<<<EVIDENCE"
FENCE_CLOSE = "EVIDENCE>>>"
MAX_QUESTIONS_SHOWN = 8
MAX_DOCS_SHOWN = 40


def _clean(value, limit: int = 80) -> str:
    """Evidence is untrusted: collapse whitespace, defuse fence lookalikes, truncate."""
    text = " ".join(str(value).split())
    text = text.replace(FENCE_OPEN, "[removed]").replace(FENCE_CLOSE, "[removed]")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _f(x: float) -> str:
    return f"{x:.3f}"


def _opt(value, fmt) -> str:
    return fmt(value) if value is not None else "(not provided)"


def _config_line(cfg: dict) -> str:
    keys = ("chunk_size", "chunk_overlap", "top_k", "embedding_model")
    return " ".join(f"{k}={_clean(cfg.get(k))}" for k in keys)


def _manifest_line(m: IndexManifest) -> str:
    docs = m.doc_ids
    shown = ", ".join(_clean(d, 60) for d in docs[:MAX_DOCS_SHOWN])
    more = f", +{len(docs) - MAX_DOCS_SHOWN} more" if len(docs) > MAX_DOCS_SHOWN else ""
    return (f"built_with_index_hash={_clean(m.built_with_index_hash)} "
            f"embedder={_clean(m.embedder_name)} chunks={m.chunk_count} "
            f"documents={len(docs)} [{shown}{more}]")


def render_evidence(ev: IncidentEvidence) -> str:
    """Compact, deterministic text view of the evidence (a bounded number of lines)."""
    b, o = ev.baseline_metrics, ev.observed_metrics
    results = sorted(ev.question_results,
                     key=lambda r: (r.recall, r.reciprocal_rank, r.question_id))
    n = len(results)
    n_recall = sum(r.recall < 1 for r in results)
    n_rank = sum(r.reciprocal_rank < 1 for r in results)
    imperfect = [r for r in results if r.recall < 1 or r.reciprocal_rank < 1]
    shown = imperfect[:MAX_QUESTIONS_SHOWN]

    lines = [
        FENCE_OPEN,
        f"serving_config: {_opt(ev.serving_config, _config_line)}",
        f"serving_index_hash: {_opt(ev.serving_index_hash, _clean)}",
        f"query_embedder: {_opt(ev.query_embedder_name, _clean)}",
        f"index: {_opt(ev.index_manifest, _manifest_line)}",
        f"baseline_config: {_opt(ev.baseline_config, _config_line)}",
        f"baseline_index: {_opt(ev.baseline_manifest, _manifest_line)}",
        f"metrics (k={o.k}): baseline recall={_f(b.recall_at_k)} mrr={_f(b.mrr)} "
        f"mean_top_score={_f(b.mean_top_score)} | observed recall={_f(o.recall_at_k)} "
        f"mrr={_f(o.mrr)} mean_top_score={_f(o.mean_top_score)} | "
        f"delta_recall={ev.delta_recall:+.3f} delta_mrr={ev.delta_mrr:+.3f}",
        f"questions: {n} total, {n_recall} with recall<1, {n_rank} with the right document not ranked first",
    ]
    if shown:
        lines.append(f"worst questions (showing {len(shown)} of {len(imperfect)} imperfect):")
        for r in shown:
            gold = ",".join(_clean(g, 40) for g in r.gold_doc_ids)
            got = ",".join(_clean(d, 40) for d in r.retrieved_doc_ids[:3])
            lines.append(f"- {_clean(r.question_id, 20)} gold=[{gold}] retrieved_top3=[{got}] "
                         f"recall={r.recall:.2f} rr={r.reciprocal_rank:.2f}")
    lines.append(FENCE_CLOSE)
    return "\n".join(lines)
