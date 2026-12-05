"""Demo UI for the AI Incident Investigator.

- Live demo tab: ask the real RAG app, break it, investigate, approve a fix, verify. LLM calls
  are cached, and an Offline toggle (or any provider error) falls back to no-LLM paths.
- Results tabs: read app/demo_data.json only; they make no API calls.

    uv run python -m app.build_demo_data     # refresh the results data (no API calls)
    uv run streamlit run app/demo.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "app" and the packages import

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).with_name("demo_data.json")

st.set_page_config(page_title="AI Incident Investigator", layout="wide")


@st.cache_data
def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


from app import live_tab  # noqa: E402

if not DATA.exists():
    st.error("app/demo_data.json is missing. Run: uv run python -m app.build_demo_data")
    st.stop()
data = load()
splits = list(data["splits"])

st.title("AI Incident Investigator")
st.caption("Why did my RAG app get worse? An investigator that diagnoses retrieval regressions, "
           "graded on a benchmark of incidents whose true cause is known.")

tab_live, tab_overview, tab_explorer, tab_rigour = st.tabs(
    ["Live demo", "Overview and results", "Incident explorer", "How we keep it honest"])


# ---------------------------------------------------------------- overview
with tab_overview:
    if True:
        st.subheader("The idea")
        st.markdown(
            "1. A small **RAG search app** answers questions over 14 documents "
            "(MiniLM embeddings, exact FAISS search, top-5 retrieval).\n"
            "2. A **fault injector** breaks it in known ways: fewer results per query, documents "
            "missing from the index, the wrong embedding model. **Controls** change something "
            "harmless and must be called *no incident*.\n"
            "3. Each broken version becomes a **scenario**: the evidence an engineer would see.\n"
            "4. **Investigators** read the evidence and name the cause. Because we caused each "
            "break, every answer can be graded.\n"
            "5. LLM investigators are compared with **no-AI baselines** on the same scenarios.")
    if True:
        st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica", fontsize=11];
  app [label="RAG app (healthy)\\nrecall@5 1.00, MRR 0.77"];
  inj [label="Fault injector\\n(known cause)"];
  ev [label="Evidence\\nmetrics, per-question results,\\nconfigs (full level only)"];
  l1 [label="L1 measurements\\n(deterministic numbers)"];
  inv [label="Investigator\\nLLM or rules"];
  grade [label="Grade vs truth"];
  app -> inj -> ev; ev -> l1 -> inv; ev -> inv; inv -> grade; }""", use_container_width=True)

    split = st.radio("Split", splits, horizontal=True, key="ov_split", index=len(splits) - 1,
                     help="dev = practice set used while building; test = frozen final exam")
    sd = data["splits"][split]
    table = pd.DataFrame(sd["table"])
    st.subheader(f"Results on the {split} split ({sd['n_incidents']} incidents x 2 evidence levels)")

    def frac(a, b):
        return f"{a}/{b}"

    shown = pd.DataFrame({
        "investigator": table["investigator"],
        "type": table["kind"].map({"llm": "LLM", "rule": "no AI"}),
        "correct": [f"{c}/{n}  ({100 * c / n:.0f}%)" for c, n in zip(table["correct"], table["n"])],
        "incidents": [frac(a, b) for a, b in zip(table["incidents"], table["n_incidents"])],
        "controls": [frac(a, b) for a, b in zip(table["controls"], table["n_controls"])],
        "full evidence": [frac(a, b) for a, b in zip(table["full"], table["n_full"])],
        "metrics only": [frac(a, b) for a, b in zip(table["metrics_only"], table["n_metrics_only"])],
        "abstained": table["abstained"],
    })
    st.dataframe(shown, hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Accuracy at metrics only** (the hard level: no configs, only symptoms)")
        chart = pd.DataFrame({"investigator": [n.split(" (")[0] for n in table["investigator"]],
                              "type": table["kind"].map({"llm": "LLM", "rule": "no AI"}),
                              "accuracy": table["metrics_only"] / table["n_metrics_only"]})
        bars = alt.Chart(chart).mark_bar().encode(
            x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("investigator:N", sort=list(chart["investigator"]), title=None),
            color=alt.Color("type:N", legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["investigator", alt.Tooltip("accuracy:Q", format=".0%")])
        st.altair_chart(bars.properties(height=260), use_container_width=True)
    with c2:
        st.markdown("**Incident attribution by family** (correct of n)")
        fam = pd.DataFrame(sd["families"]).T.sort_index()
        short = {c: c.split(" (")[0].replace("rules over L1", "rules/L1") for c in fam.columns if c != "n"}
        fam_view = pd.DataFrame({short[c]: [f"{int(a)}/{int(n)}" for a, n in zip(fam[c], fam["n"])]
                                 for c in short}, index=fam.index)
        st.dataframe(fam_view, use_container_width=True)

    st.subheader("What the numbers say")
    if split == "dev":
        st.markdown(
            "- **Controls are free.** Any rule that reads the 0.10 threshold gets all of them right.\n"
            "- **With full evidence the LLM is perfect (17/17).** The configs nearly spell out the cause.\n"
            "- **With metrics only, the original LLM did no better than a one-line threshold rule** "
            "(11/17 each).\n"
            "- **A prompt fix helped** (14/17): the LLM had been abstaining because it was told not to "
            "guess withheld fields.\n"
            "- **Adding the L1 measurements did not help the LLM** (13/17), but **four simple rules over "
            "the same measurements get 17/17**. The facts were there; the LLM did not use them.\n"
            "- Dev is where we designed things, so it flatters everyone. The test split decides.")
    else:
        st.markdown(
            "- **The final exam, run once** on frozen, tagged code, scored against criteria written "
            "before L1 existed. It includes two fault types never seen while building.\n"
            "- **Four simple rules beat every LLM version** at metrics only (24 of 30 incidents, "
            "against 18 for the best LLM).\n"
            "- **L1 failed its pre-registered test.** It helped the LLM on 4 incidents and hurt it on "
            "1 (p = 0.19, not significant).\n"
            "- **The clearest miss:** when every query returned only 1 document, the LLM still blamed "
            "missing documents (0 of 6), even with that fact written in its input. The rules got 6 of 6.\n"
            "- **The LLM still beats a one-line threshold rule** (18 vs 6, p = 0.0002) and raised "
            "**no false alarms** on any healthy system.\n"
            "- **Nobody diagnosed the unseen stale-corpus fault** at metrics only. New failure types "
            "remain the open problem, which is where experiments (L3) would come in.\n"
            "- The prompt fix that helped on dev did **not** hold on test: held-out data matters.")

# ---------------------------------------------------------------- explorer
with tab_explorer:
    scen = pd.DataFrame(data["scenarios"])
    f1, f2, f3, f4 = st.columns(4)
    split_x = f1.selectbox("Split", splits, key="ex_split", index=len(splits) - 1)
    level_x = f2.selectbox("Evidence level", ["metrics_only", "full"])
    fams = sorted(scen.loc[scen["split"] == split_x, "family"].unique())
    fam_x = f3.selectbox("Family", ["any"] + fams)
    only_miss = f4.checkbox("Only where an LLM was wrong")

    pick = scen[(scen["split"] == split_x) & (scen["level"] == level_x)]
    if fam_x != "any":
        pick = pick[pick["family"] == fam_x]
    if only_miss:
        pick = pick[pick.apply(lambda r: any(v["verdict"] != r["truth"] for k, v in r["investigators"].items()
                                             if "LLM" in k), axis=1)]
    if pick.empty:
        st.info("No scenario matches these filters.")
    else:

        labels = {r["id"]: f"{r['id']}  ({'incident' if r['is_incident'] else 'control'}?)" for _, r in pick.iterrows()}
        sid = st.selectbox("Scenario (ids are opaque on purpose, so the name cannot leak the answer)",
                           list(labels), format_func=lambda i: i)
        s = pick[pick["id"] == sid].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("recall@5", f"{s['observed']['recall_at_k']:.3f}", f"{s['delta_recall']:+.3f}")
        m2.metric("MRR", f"{s['observed']['mrr']:.3f}", f"{s['delta_mrr']:+.3f}")
        m3.metric("mean top score", f"{s['observed']['mean_top_score']:.3f}",
                  f"{s['observed']['mean_top_score'] - s['baseline']['mean_top_score']:+.3f}")
        crosses = s["delta_recall"] <= -0.0999 or s["delta_mrr"] <= -0.0999
        m4.metric("crosses the 0.10 threshold?", "yes" if crosses else "no")

        ev_col, l1_col = st.columns(2)
        with ev_col:
            st.markdown("**What the investigator sees** (rendered evidence, fenced as untrusted)")
            st.code(s["evidence_text"], language=None, wrap_lines=True)
        with l1_col:
            st.markdown("**L1 measurements** (numbers only; a test bans cause words)")
            st.code(s["findings_text"], language=None, wrap_lines=True)

        with st.expander("Per-question results"):
            st.dataframe(pd.DataFrame(s["questions"]), hide_index=True, use_container_width=True)

        st.markdown("**Diagnoses**")
        reveal = st.toggle("Reveal the true cause", value=False)
        rows = []
        for name, v in s["investigators"].items():
            verdict = v["verdict"]
            mark = ("✅" if verdict == s["truth"] else ("⚪ abstained" if verdict == "inconclusive" else "❌")) if reveal else ""
            rows.append({"investigator": name, "verdict": verdict, "result": mark,
                         "top 3 hypotheses": ", ".join(v["top3"]), "reasoning (LLM)": v["why"]})
        st.dataframe(pd.DataFrame(rows).drop(columns=["reasoning (LLM)"]), hide_index=True,
                     use_container_width=True)
        for r in rows:
            if r["reasoning (LLM)"]:
                st.markdown(f"**{r['investigator']}** said *{r['verdict']}*: {r['reasoning (LLM)']}")
        if reveal:
            st.success(f"Truth: **{s['truth']}**  (family: {s['family']}"
                       + (f", plus a harmless confounder: {s['confounder']}" if s["confounder"] else "")
                       + (", a family never seen in dev" if s["unseen_family"] else "") + ")")
            st.markdown(f"What was injected: {s['what_happened']}  \nFix: {s['fix_hint']}")


# ---------------------------------------------------------------- rigour
with tab_rigour:
    st.subheader("Practice set and final exam")
    st.markdown(
        "- **Dev split** (practice): everything was designed and tuned here, including the L1 "
        "measurements and the rules, after reading the LLM's mistakes.\n"
        "- **Test split** (final exam): 36 incidents, 6 per family, including **two fault families "
        "never seen in dev** (a different revision of the embedding model; an index built from "
        "an older copy of the documents). Run once, at the end.\n"
        "- **Both evidence levels of an incident share a split**, so the full version cannot "
        "leak the answer to the metrics-only version.")
    meta = data["meta"]
    st.subheader("Frozen and pre-registered")
    a, b = st.columns(2)
    a.metric("test scenarios", meta["test_scenarios"])
    b.metric("hash matches the pre-registration", "yes" if meta["hash_matches"] else "NO")
    st.code(f"test_scenarios_sha256: {meta['test_hash']}", language=None)
    st.markdown(
        "The benchmark refuses to run the test split unless the code is committed, HEAD is at a "
        "git tag, and the 72 test files hash to the registered value. The success criteria were "
        "written and tagged (`prereg-v1`) **before** the L1 code existed.")
    with st.expander("Read the pre-registration"):
        st.markdown(meta["prereg_text"])

    if meta.get("test_results_md"):
        st.subheader("The verdict, scored exactly as pre-registered")
        with st.expander("Read the full test results (docs/results/TEST_RESULTS.md)", expanded=True):
            md = meta["test_results_md"]
            md = md.replace("\n## ", "\n#### ").replace("# Test-split results", "### Test-split results", 1)
            st.markdown(md)

    for split in splits:
        st.subheader(f"Paired comparisons on {split} (incidents only, exact McNemar, two-sided)")
        st.caption("Both investigators answer the same incidents, so only the disagreements count. "
                   "'A only' = incidents A got right and B got wrong.")
        pairs = pd.DataFrame(data["splits"][split]["paired"]).rename(
            columns={"a": "A", "b": "B", "a_only": "A only", "b_only": "B only", "p": "p-value"})
        st.dataframe(pairs, hide_index=True, use_container_width=True)
        prov = data["splits"][split]["provenance"]
        if prov.get("git_tag"):
            st.caption(f"Run at tag {prov['git_tag']}, commit {prov['git_commit']}")

    st.subheader("Known weaknesses (stated, not hidden)")
    st.markdown(
        "- 28 eval questions and 14 documents: one question moves recall by 0.036.\n"
        "- Faults are injected, not natural; the LLM picks from a closed list of causes.\n"
        "- Small samples: about 5 one-sided disagreements are needed for p < 0.05.\n"
        "- Production has no gold labels; this evidence assumes a labelled eval run.")
    st.caption(f"Data built {meta['generated_at']} from commit {meta['git_commit']}. "
               "Replay only: this page makes no API calls.")

# ---------------------------------------------------------------- live demo
# Rendered last on purpose: loading the embedding model takes a while on first run, and the
# results tabs (already filled above) stay usable meanwhile.
with tab_live:
    live_tab.render()
