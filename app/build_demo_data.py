"""Bundle everything the demo UI shows into one JSON file. No API calls.

    uv run python -m app.build_demo_data            # dev split only
    uv run python -m app.build_demo_data --include-test   # only AFTER the frozen test run

Why a separate build step: the UI then needs only streamlit and the JSON file, so it starts
instantly, cannot make a live call, and works even on a laptop without the torch/faiss stack.
Test scenarios are left out by default: computing anything on them before the one frozen
test run would be a peek.
"""
from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
import json
import subprocess
from datetime import datetime, timezone
from math import comb
from pathlib import Path

from benchmark import freeze
from benchmark.faults import TEST_ONLY_FAULTS
from investigator.baselines import make_baselines
from investigator.diagnosis import ROOT_CAUSE_DEFINITIONS, truth_label
from investigator.l1 import measure, render_findings
from investigator.render import render_evidence
from investigator.runner import load_scenarios
from investigator.scoring import BenchmarkReport

LLM_ORDER = {"l0-v1": "L0 v1 (LLM)", "l0-v2": "L0 v2 (LLM, prompt fix)",
             "l0-v2-l1": "L0 v2 + L1 (LLM + measurements)"}
BASELINE_LABELS = {"majority": "majority (no AI)", "threshold_rule": "threshold rule (no AI)",
                   "rules_only": "rules over L1 (no AI)"}


def load_reports(results: Path, split: str) -> dict[str, BenchmarkReport]:
    out = {}
    for p in sorted(results.glob(f"*-{split}-r1.json")):
        r = BenchmarkReport.model_validate_json(p.read_text(encoding="utf-8"))
        if r.meta.namespace in LLM_ORDER and r.meta.split == split:
            out[r.meta.namespace] = r
    return dict(sorted(out.items(), key=lambda kv: list(LLM_ORDER).index(kv[0])))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def row(name: str, kind: str, verdicts: dict[str, str], scen) -> dict:
    """Score one investigator's verdicts (scenario id -> verdict) on these scenarios."""
    def ok(s):
        return verdicts.get(s.scenario_id) == truth_label(s.label.fault_type)
    inc = [s for s in scen if s.label.is_incident]
    ctl = [s for s in scen if not s.label.is_incident]
    by = lambda lvl: [s for s in scen if s.evidence_level == lvl]  # noqa: E731
    return {
        "investigator": name, "kind": kind,
        "correct": sum(map(ok, scen)), "n": len(scen),
        "incidents": sum(map(ok, inc)), "n_incidents": len(inc),
        "controls": sum(map(ok, ctl)), "n_controls": len(ctl),
        "full": sum(map(ok, by("full"))), "n_full": len(by("full")),
        "metrics_only": sum(map(ok, by("metrics_only"))), "n_metrics_only": len(by("metrics_only")),
        "abstained": sum(verdicts.get(s.scenario_id) == "inconclusive" for s in scen),
    }


def git_commit() -> str | None:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False,
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def build(scenarios_dir: str, results_dir: str, include_test: bool) -> dict:
    results = Path(results_dir)
    dev = load_scenarios(scenarios_dir, split="dev")
    splits = {"dev": dev}
    if include_test:
        splits["test"] = load_scenarios(scenarios_dir, split="test")

    baselines = make_baselines(dev)  # fitted on dev labels only, as in every report
    data: dict = {"splits": {}, "scenarios": []}
    for split, scen in splits.items():
        reports = load_reports(results, split)
        llm_verdicts = {ns: {o.scenario_id: (o.verdict or "format_failure") for o in r.outcomes}
                        for ns, r in reports.items()}
        llm_detail = {ns: {o.scenario_id: o for o in r.outcomes} for ns, r in reports.items()}
        base_verdicts = {b.name: {s.scenario_id: b.investigate(s.evidence).diagnosis.verdict
                                  for s in scen} for b in baselines}
        table = [row(LLM_ORDER[ns], "llm", v, scen) for ns, v in llm_verdicts.items()]
        table += [row(BASELINE_LABELS[k], "rule", v, scen) for k, v in base_verdicts.items()]

        families: dict = {}
        for s in scen:
            if not s.label.is_incident:
                continue
            key = f"{s.label.fault_type} / {s.evidence_level}"
            fam = families.setdefault(key, {"n": 0})
            fam["n"] += 1
            for ns, v in llm_verdicts.items():
                fam[LLM_ORDER[ns]] = fam.get(LLM_ORDER[ns], 0) + (v.get(s.scenario_id) == truth_label(s.label.fault_type))
            for k, v in base_verdicts.items():
                fam[BASELINE_LABELS[k]] = fam.get(BASELINE_LABELS[k], 0) + (v.get(s.scenario_id) == truth_label(s.label.fault_type))

        # paired comparisons between consecutive rungs and against the rules
        pairs = []
        names = list(llm_verdicts)
        comparisons = [(a, b) for a, b in zip(names, names[1:])]
        if names:
            comparisons.append((names[-1], "rules_only"))
        for a, b in comparisons:
            va = llm_verdicts[a]
            vb = llm_verdicts.get(b) or base_verdicts[b]
            for level in ("metrics_only", "full"):
                inc = [s for s in scen if s.label.is_incident and s.evidence_level == level]
                ra = [va.get(s.scenario_id) == truth_label(s.label.fault_type) for s in inc]
                rb = [vb.get(s.scenario_id) == truth_label(s.label.fault_type) for s in inc]
                only_a = sum(x and not y for x, y in zip(ra, rb))
                only_b = sum(y and not x for x, y in zip(ra, rb))
                pairs.append({"a": LLM_ORDER.get(a, a), "b": LLM_ORDER.get(b, BASELINE_LABELS.get(b, b)),
                              "level": level, "a_only": only_a, "b_only": only_b,
                              "p": mcnemar_p(only_a, only_b)})

        meta = next(iter(reports.values())).meta if reports else None
        data["splits"][split] = {
            "table": table, "families": families, "paired": pairs,
            "n_incidents": len({(s.label.fault_type, s.label.seed, json.dumps(s.label.params, sort_keys=True), s.label.confounder) for s in scen}),
            "provenance": {"git_tag": getattr(meta, "git_tag", None),
                           "git_commit": getattr(meta, "git_commit", None),
                           "test_scenarios_sha256": getattr(meta, "test_scenarios_sha256", None)},
        }

        for s in scen:
            ev = s.evidence
            inv = {}
            for ns in llm_verdicts:
                o = llm_detail[ns].get(s.scenario_id)
                if o:
                    inv[LLM_ORDER[ns]] = {"verdict": o.verdict or "format_failure", "top3": o.top3,
                                          "why": o.rationale or ""}
            for k, v in base_verdicts.items():
                inv[BASELINE_LABELS[k]] = {"verdict": v[s.scenario_id], "top3": [], "why": ""}
            data["scenarios"].append({
                "id": s.scenario_id, "split": split, "level": s.evidence_level,
                "family": s.label.fault_type, "unseen_family": s.label.fault_type in TEST_ONLY_FAULTS,
                "confounder": s.label.confounder, "truth": truth_label(s.label.fault_type),
                "is_incident": s.label.is_incident, "what_happened": s.label.root_cause,
                "fix_hint": s.label.fix_hint,
                "baseline": ev.baseline_metrics.model_dump(), "observed": ev.observed_metrics.model_dump(),
                "delta_recall": ev.delta_recall, "delta_mrr": ev.delta_mrr,
                "questions": [{"question": r.question_id, "gold": ", ".join(r.gold_doc_ids),
                               "retrieved": ", ".join(r.retrieved_doc_ids), "recall": r.recall,
                               "rr": round(r.reciprocal_rank, 3), "top_score": r.top_score}
                              for r in ev.question_results],
                "evidence_text": render_evidence(ev),
                "findings_text": render_findings(measure(ev)),
                "investigators": inv,
            })

    digest, n_test = freeze.scenario_set_hash(scenarios_dir, "test")
    registered = freeze.preregistered_hash()
    prereg = Path(freeze.PREREG_PATH)
    data["meta"] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "labels": ROOT_CAUSE_DEFINITIONS,
        "test_hash": digest, "test_scenarios": n_test, "registered_hash": registered,
        "hash_matches": digest == registered,
        "prereg_text": prereg.read_text(encoding="utf-8") if prereg.exists() else "",
        "include_test": include_test,
        "test_results_md": (results / "TEST_RESULTS.md").read_text(encoding="utf-8")
        if include_test and (results / "TEST_RESULTS.md").exists() else "",
    }
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build app/demo_data.json for the demo UI")
    parser.add_argument("--scenarios", default="benchmark/scenarios")
    parser.add_argument("--results", default="docs/results")
    parser.add_argument("--out", default="app/demo_data.json")
    parser.add_argument("--include-test", action="store_true",
                        help="include the test split; only after the frozen test run")
    args = parser.parse_args(argv)
    if args.include_test and not load_reports(Path(args.results), "test"):
        print("REFUSED: no test-split reports in docs/results yet. Run step 5 first; computing "
              "on the test split before that would be a peek.")
        return 2
    data = build(args.scenarios, args.results, args.include_test)
    Path(args.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    n = len(data["scenarios"])
    print(f"wrote {args.out}: {n} scenarios, splits {list(data['splits'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
