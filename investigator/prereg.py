"""Score the test run against docs/results/PREREGISTRATION.md, exactly as registered.

    uv run python -m investigator.prereg          # writes docs/results/TEST_RESULTS.md

Registered analysis (section 3 and 4 of the pre-registration):
- primary measure: incident attribution at metrics_only over the 30 test incidents;
- exact McNemar, one-sided, paired by incident, alpha 0.05;
- H1 l0-v2+L1 > l0-v2; H2 l0-v2+L1 > threshold_rule; H3 l0-v2+L1 > rules_only;
- L1 fails if: H1 not supported; or at full it gets >= 2 fewer incidents than l0-v2; or it
  raises more than 1 false alarm across the 12 control runs.
"""
from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
from math import comb
from pathlib import Path

from benchmark.schemas import Scenario

from .baselines import make_baselines
from .diagnosis import truth_label
from .runner import load_scenarios
from .scoring import BenchmarkReport

ALPHA = 0.05


def one_sided_p(wins: int, losses: int) -> float:
    """P(X >= wins) for X ~ Binomial(wins + losses, 1/2): chance of doing at least this well
    if both methods were equally good."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(comb(n, i) for i in range(wins, n + 1)) / 2 ** n


def verdicts_from_report(report: BenchmarkReport) -> dict[str, str]:
    return {o.scenario_id: (o.verdict or "format_failure") for o in report.outcomes}


def paired(a: dict[str, str], b: dict[str, str], scenarios: list[Scenario]) -> dict:
    ok = lambda v, s: v.get(s.scenario_id) == truth_label(s.label.fault_type)  # noqa: E731
    wins = sum(ok(a, s) and not ok(b, s) for s in scenarios)
    losses = sum(ok(b, s) and not ok(a, s) for s in scenarios)
    return {"a_correct": sum(ok(a, s) for s in scenarios), "b_correct": sum(ok(b, s) for s in scenarios),
            "n": len(scenarios), "a_only": wins, "b_only": losses, "p_one_sided": round(one_sided_p(wins, losses), 4)}


def analyse(scenarios_dir: str, reports: dict[str, BenchmarkReport]) -> dict:
    test = load_scenarios(scenarios_dir, split="test")
    dev = load_scenarios(scenarios_dir, split="dev")
    v = {ns: verdicts_from_report(r) for ns, r in reports.items()}
    for b in make_baselines(dev):
        v[b.name] = {s.scenario_id: b.investigate(s.evidence).diagnosis.verdict for s in test}

    inc = lambda lvl: [s for s in test if s.label.is_incident and s.evidence_level == lvl]  # noqa: E731
    controls = [s for s in test if not s.label.is_incident]
    l1, v2 = v["l0-v2-l1"], v["l0-v2"]
    h1 = paired(l1, v2, inc("metrics_only"))
    h2 = paired(l1, v["threshold_rule"], inc("metrics_only"))
    h3 = paired(l1, v["rules_only"], inc("metrics_only"))
    full = paired(l1, v2, inc("full"))
    false_alarms = sum(l1.get(s.scenario_id) not in ("no_incident", None) for s in controls)
    failures = []
    if h1["p_one_sided"] >= ALPHA:
        failures.append("H1 not supported: L1 did not significantly improve metrics_only attribution")
    if v2_minus := full["b_correct"] - full["a_correct"]:
        if v2_minus >= 2:
            failures.append(f"at full evidence L1 got {v2_minus} fewer incidents right than l0-v2")
    if false_alarms > 1:
        failures.append(f"{false_alarms} false alarms on the {len(controls)} control runs")

    def table_row(name: str) -> dict:
        vv = v[name]
        ok = lambda s: vv.get(s.scenario_id) == truth_label(s.label.fault_type)  # noqa: E731
        fams = sorted({s.label.fault_type for s in test if s.label.is_incident})
        return {"investigator": name, "correct": sum(map(ok, test)), "n": len(test),
                "controls": sum(map(ok, controls)), "n_controls": len(controls),
                "full": sum(map(ok, inc("full"))), "metrics_only": sum(map(ok, inc("metrics_only"))),
                "n_incidents_per_level": len(inc("full")),
                "families": {f: {lvl: f"{sum(ok(s) for s in inc(lvl) if s.label.fault_type == f)}/"
                                      f"{sum(1 for s in inc(lvl) if s.label.fault_type == f)}"
                                 for lvl in ("full", "metrics_only")} for f in fams},
                "abstained": sum(vv.get(s.scenario_id) == "inconclusive" for s in test)}

    order = [n for n in ("l0-v1", "l0-v2", "l0-v2-l1") if n in v] + ["majority", "threshold_rule", "rules_only"]
    return {"rows": [table_row(n) for n in order], "H1": h1, "H2": h2, "H3": h3, "full_vs_v2": full,
            "false_alarms": false_alarms, "n_control_runs": len(controls),
            "l1_failed": bool(failures), "failures": failures,
            "rules_at_least_as_good": h3["b_correct"] >= h3["a_correct"],
            "provenance": {ns: {"tag": r.meta.git_tag, "commit": r.meta.git_commit,
                                "hash": r.meta.test_scenarios_sha256,
                                "live_calls": r.summary.live_calls} for ns, r in reports.items()}}


def to_markdown(a: dict) -> str:
    def h(name, d, label):
        verdict = "supported" if d["p_one_sided"] < ALPHA else "not supported"
        return (f"| {name} | {label} | {d['a_correct']}/{d['n']} vs {d['b_correct']}/{d['n']} | "
                f"{d['a_only']} vs {d['b_only']} | {d['p_one_sided']} | {verdict} |")
    lines = ["# Test-split results (scored against PREREGISTRATION.md)", "",
             "Generated by `uv run python -m investigator.prereg`. Every investigator was run once on "
             "the frozen test split.", "",
             "## Verdict on L1", "",
             ("**L1 FAILED the pre-registered criteria:**" if a["l1_failed"] else "**L1 met the pre-registered criteria.**")]
    lines += [f"- {f}" for f in a["failures"]]
    if a["rules_at_least_as_good"]:
        lines += ["", "As pre-registered: rules_only scored at least as high as l0-v2+L1 at metrics_only, "
                      "so the measurements, not the LLM, carry the result."]
    lines += ["", "## Hypotheses (metrics_only, 30 test incidents, exact one-sided McNemar)", "",
              "| test | comparison | correct (A vs B) | discordant (A only vs B only) | p | result |",
              "|---|---|---|---|---|---|",
              h("H1", a["H1"], "l0-v2+L1 vs l0-v2"),
              h("H2", a["H2"], "l0-v2+L1 vs threshold_rule"),
              h("H3", a["H3"], "l0-v2+L1 vs rules_only"),
              "", f"Full evidence, l0-v2+L1 vs l0-v2: {a['full_vs_v2']['a_correct']} vs "
                  f"{a['full_vs_v2']['b_correct']} of {a['full_vs_v2']['n']}.",
              f"False alarms by l0-v2+L1 on control runs: {a['false_alarms']} of {a['n_control_runs']}.",
              "", "## All investigators", "",
              "| investigator | correct | controls | incidents at full | incidents at metrics_only | abstained |",
              "|---|---|---|---|---|---|"]
    for r in a["rows"]:
        n = r["n_incidents_per_level"]
        lines.append(f"| {r['investigator']} | {r['correct']}/{r['n']} | {r['controls']}/{r['n_controls']} | "
                     f"{r['full']}/{n} | {r['metrics_only']}/{n} | {r['abstained']} |")
    fams = list(a["rows"][0]["families"])
    lines += ["", "## Incident attribution by family (full / metrics_only)", "",
              "| family | " + " | ".join(r["investigator"] for r in a["rows"]) + " |",
              "|---|" + "---|" * len(a["rows"])]
    for f in fams:
        lines.append(f"| {f} | " + " | ".join(
            f"{r['families'][f]['full']} / {r['families'][f]['metrics_only']}" for r in a["rows"]) + " |")
    lines += ["", "embedding_drift and stale_corpus never appear in dev.", "", "## Provenance", ""]
    for ns, p in a["provenance"].items():
        lines.append(f"- {ns}: tag {p['tag']}, commit {p['commit']}, scenario hash {p['hash']}, "
                     f"{p['live_calls']} live calls")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the test run against the pre-registration")
    parser.add_argument("--scenarios", default="benchmark/scenarios")
    parser.add_argument("--results", default="docs/results")
    parser.add_argument("--out", default="docs/results/TEST_RESULTS.md")
    args = parser.parse_args(argv)
    reports = {}
    for p in sorted(Path(args.results).glob("*-test-r1.json")):
        r = BenchmarkReport.model_validate_json(p.read_text(encoding="utf-8"))
        reports[r.meta.namespace] = r
    missing = {"l0-v2", "l0-v2-l1"} - set(reports)
    if missing:
        print(f"missing test reports for {sorted(missing)} in {args.results}")
        return 2
    text = to_markdown(analyse(args.scenarios, reports))
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
