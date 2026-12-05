"""The "Live demo" tab: ask -> break -> investigate -> approve fix -> verify."""
import pandas as pd
import streamlit as st

from app import live

DEFAULT_QUESTIONS = [
    "How long should a client wait before retrying after being throttled on the current API version?",
    "How many requests per minute can an Enterprise key send on the v2 API?",
    "How do I verify that a webhook really came from Nimbus Billing?",
    "Can I get a refund on a subscription after the renewal date?",
]


@st.cache_resource(show_spinner="Loading the RAG app (MiniLM + FAISS)...")
def world() -> live.DemoWorld:
    return live.load_world()


def _client(offline: bool):
    return live.make_client(offline=offline)


def _state():
    s = st.session_state
    s.setdefault("fault", None)          # key of the injected fault, None = healthy
    s.setdefault("fixed", False)
    s.setdefault("investigation", None)
    s.setdefault("verification", None)
    s.setdefault("service_after", None)
    return s


def _service(w):
    s = _state()
    if s.fixed and s.service_after is not None:
        return s.service_after
    if s.fault is None:
        return w.healthy_service()
    return w.broken_service(s.fault)


def _show_answer(result: live.AnswerResult, label: str):
    a = result.answer
    st.markdown(f"**{label}**")
    if a.found:
        st.success(a.answer)
    else:
        st.warning(a.answer or "I don't know.")
    st.caption(f"sources: {', '.join(a.sources) or 'none'} | answer by: {result.mode}")
    with st.expander(f"Retrieved passages ({len(result.passages)})"):
        for p in result.passages:
            st.markdown(f"`{p['doc_id']}` score {p['score']}")
            st.text(p["text"][:400])


def render():
    w = world()
    s = _state()

    top = st.columns([3, 1])
    top[0].markdown("Ask the RAG app a question, break it, then let the investigator find the "
                    "cause and propose a fix that a human approves.")
    offline = top[1].toggle("Offline (replay only)", value=False,
                            help="Use only cached LLM answers. Anything not cached falls back to "
                                 "no-LLM answers and the rules investigator, so nothing can fail.")
    client, model, status = _client(offline)
    top[1].caption(status)

    # ---- 1. ask
    st.subheader("1. Ask the app")
    choice = st.selectbox("Pick a question or type your own", DEFAULT_QUESTIONS + ["(type my own)"])
    question = st.text_input("Question", value="" if choice == "(type my own)" else choice)

    state_label = ("healthy" if s.fault is None else
                   ("fixed" if s.fixed else f"BROKEN: {live.FAULTS[s.fault].title}"))
    st.markdown(f"App state: **{state_label}**")
    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Retrieving and answering..."):
            st.session_state["last_answer"] = (state_label, live.ask(_service(w), question, client, model))
    if "last_answer" in st.session_state:
        label, result = st.session_state["last_answer"]
        _show_answer(result, f"Answer (app was {label})")

    # ---- 2. break
    st.subheader("2. Break it")
    cols = st.columns([3, 1, 1])
    fault_key = cols[0].selectbox("Fault to inject", list(live.FAULTS),
                                  format_func=lambda k: live.FAULTS[k].title)
    cols[0].caption(live.FAULTS[fault_key].explain)
    if cols[1].button("Inject fault"):
        s.fault, s.fixed, s.investigation, s.verification, s.service_after = fault_key, False, None, None, None
        st.session_state.pop("last_answer", None)
        st.rerun()
    if cols[2].button("Reset to healthy"):
        s.fault, s.fixed, s.investigation, s.verification, s.service_after = None, False, None, None, None
        st.session_state.pop("last_answer", None)
        st.rerun()
    st.caption("After injecting, scroll up and ask the same question again.")

    # ---- 3. investigate
    st.subheader("3. Investigate")
    c = st.columns(3)
    level = c[0].radio("Evidence the investigator may see", ["full", "metrics_only"],
                       help="metrics_only hides configs and manifests: diagnose from symptoms only")
    who = c[1].radio("Investigator", ["LLM (L0 v2)", "LLM + L1 measurements", "rules only (no AI)"])
    if c[2].button("Run the investigation", type="primary"):
        with st.spinner("Running the 28-question eval and investigating..."):
            ev = live.collect_evidence(w, _service(w), level)
            use_llm = not who.startswith("rules")
            version = "l0-v2-l1" if "L1" in who else "l0-v2"
            s.investigation = live.safe_investigate(ev, use_llm, client, model, version)
            s.verification = None
    inv = s.investigation
    if inv is not None:
        ev = inv.evidence
        m = st.columns(4)
        m[0].metric("recall@5", f"{ev.observed_metrics.recall_at_k:.3f}", f"{ev.delta_recall:+.3f}")
        m[1].metric("MRR", f"{ev.observed_metrics.mrr:.3f}", f"{ev.delta_mrr:+.3f}")
        m[2].metric("mean top score", f"{ev.observed_metrics.mean_top_score:.3f}",
                    f"{inv.findings.mean_top_score.delta:+.3f}")
        m[3].metric("docs per query (max)", inv.findings.distinct_documents_per_query_max,
                    help="k is 5; a healthy app returns up to 5 distinct documents")
        d = inv.diagnosis
        verdict_box = st.error if d.verdict not in ("no_incident",) else st.success
        verdict_box(f"Diagnosis: **{d.verdict}**  (by {inv.investigator}; {inv.mode})")
        st.markdown(d.summary)
        st.dataframe(pd.DataFrame([{"hypothesis": h.cause, "confidence": h.confidence,
                                    "evidence cited": ", ".join(h.evidence)} for h in d.hypotheses]),
                     hide_index=True, use_container_width=True)

        # ---- 4. fix
        st.subheader("4. Approve the fix and verify")
        plan = live.FIXES[d.verdict]
        st.info(f"Proposed fix: {plan.action}")
        if plan.apply is not None:
            if st.button("Approve fix (human in the loop)", type="primary"):
                before = _service(w)
                after = plan.apply(w, before)
                s.verification = live.verify(w, before, after)
                s.service_after, s.fixed = after, True
                st.session_state.pop("last_answer", None)
        if s.verification is not None:
            v = s.verification
            st.dataframe(pd.DataFrame([
                {"": "baseline (healthy)", "recall@5": v.baseline.recall_at_k, "MRR": v.baseline.mrr},
                {"": "before fix", "recall@5": v.before.recall_at_k, "MRR": v.before.mrr},
                {"": "after fix", "recall@5": v.after.recall_at_k, "MRR": v.after.mrr},
            ]), hide_index=True, use_container_width=True)
            if v.recovered:
                st.success("Verified: metrics are back within the incident threshold. "
                           "Scroll up and ask your question again.")
            else:
                st.error("The fix did NOT recover the metrics. The diagnosis was probably wrong: "
                         "roll back and escalate to a human.")
