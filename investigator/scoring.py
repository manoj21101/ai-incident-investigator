from collections import Counter
from typing import Literal

from pydantic import BaseModel

from benchmark.schemas import Scenario

from .base import InvestigationResult
from .diagnosis import truth_label

Status = Literal["correct", "abstained", "false_diagnosis", "format_failure"]
FalseKind = Literal["false_alarm", "missed_incident", "misattributed"]


class RunMeta(BaseModel):
    investigator: str
    provider: str
    model: str
    namespace: str
    repeats: int
    scenario_ids: list[str]
    split: str = "all"
    created_at: str | None = None
    # provenance, recorded for frozen (test) runs
    git_commit: str | None = None
    git_tag: str | None = None
    test_scenarios_sha256: str | None = None


class RunOutcome(BaseModel):
    scenario_id: str
    fault_type: str
    truth: str
    evidence_level: str = "full"
    confounder: str | None = None
    run_index: int
    verdict: str | None  # None when the model never produced valid output
    top3: list[str]
    rationale: str | None = None  # the model's own explanation, kept for error analysis
    status: Status
    false_kind: FalseKind | None
    in_top3: bool
    live_calls: int
    cached_calls: int
    tokens_live_in: int
    tokens_live_out: int
    tokens_cached_in: int
    tokens_cached_out: int
    cost_live_usd: float
    cost_list_usd: float  # every call at list price, cached or not
    latency_live_s: float
    error: str | None


def score_run(scenario: Scenario, result: InvestigationResult, run_index: int) -> RunOutcome:
    truth = truth_label(scenario.label.fault_type)
    d = result.diagnosis
    verdict = d.verdict if d else None
    top3 = [h.cause for h in d.hypotheses] if d else []

    if d is None:
        status: Status = "format_failure"
    elif verdict == "inconclusive":
        status = "abstained"
    elif verdict == truth:
        status = "correct"
    else:
        status = "false_diagnosis"

    false_kind: FalseKind | None = None
    if status == "false_diagnosis":
        if truth == "no_incident":
            false_kind = "false_alarm"
        elif verdict == "no_incident":
            false_kind = "missed_incident"
        else:
            false_kind = "misattributed"

    live = [r for r in result.records if not r.cached]
    cached = [r for r in result.records if r.cached]
    return RunOutcome(
        scenario_id=scenario.scenario_id, fault_type=scenario.label.fault_type, truth=truth,
        evidence_level=scenario.evidence_level, confounder=scenario.label.confounder,
        run_index=run_index, verdict=verdict, top3=top3,
        rationale=d.summary[:300] if d else None, status=status, false_kind=false_kind,
        in_top3=truth in top3, live_calls=len(live), cached_calls=len(cached),
        tokens_live_in=sum(r.input_tokens for r in live),
        tokens_live_out=sum(r.output_tokens for r in live),
        tokens_cached_in=sum(r.input_tokens for r in cached),
        tokens_cached_out=sum(r.output_tokens for r in cached),
        cost_live_usd=round(sum(r.est_cost_usd for r in live), 6),
        cost_list_usd=round(sum(r.est_cost_usd for r in result.records), 6),
        latency_live_s=round(sum(r.latency_s for r in live), 3),
        error=result.error,
    )


class ScenarioSummary(BaseModel):
    scenario_id: str
    fault_type: str
    evidence_level: str = "full"
    truth: str
    runs: int
    correct: int
    verdicts: list[str]  # "format_failure" stands in for a missing verdict
    agreement: float     # share of repeats that gave the most common verdict


class Breakdown(BaseModel):
    """Every run lands in exactly one bucket, so n = correct + abstained + wrong + format_failure."""
    n: int = 0
    correct: int = 0
    abstained: int = 0
    wrong: int = 0  # a false diagnosis: a confident answer that is not the truth
    format_failure: int = 0


def breakdown(outcomes: list["RunOutcome"]) -> Breakdown:
    c = Counter(o.status for o in outcomes)
    return Breakdown(n=len(outcomes), correct=c["correct"], abstained=c["abstained"],
                     wrong=c["false_diagnosis"], format_failure=c["format_failure"])


class Summary(BaseModel):
    n_runs: int
    n_scenarios: int
    repeats: int
    correct: int
    abstained: int
    false_diagnosis: int
    format_failure: int
    false_alarm: int
    missed_incident: int
    misattributed: int
    top3_hits: int
    incident_runs: int
    incident_correct: int
    control_runs: int
    control_correct: int
    confounded_runs: int = 0
    confounded_correct: int = 0
    fault_runs: dict[str, int] = {}
    fault_correct: dict[str, int] = {}
    level_runs: dict[str, int] = {}
    level_correct: dict[str, int] = {}
    # incidents only (controls excluded): can it name the right cause? keyed family -> level,
    # with "all" for both levels together
    incident_attribution: dict[str, dict[str, Breakdown]] = {}
    incident_by_level: dict[str, Breakdown] = {}
    controls_breakdown: Breakdown = Breakdown()
    accuracy_by_repeat: list[float]
    scenarios_always_correct: int
    scenarios_sometimes_correct: int
    scenarios_never_correct: int
    mean_agreement: float
    live_calls: int
    cached_calls: int
    tokens_live_in: int
    tokens_live_out: int
    tokens_cached_in: int
    tokens_cached_out: int
    cost_live_usd: float
    cost_list_usd: float
    latency_live_s: float
    by_scenario: list[ScenarioSummary]


class BaselineSummary(BaseModel):
    description: str
    summary: Summary


class BenchmarkReport(BaseModel):
    meta: RunMeta
    summary: Summary
    outcomes: list[RunOutcome]
    baselines: dict[str, BaselineSummary] = {}  # no-LLM references on the same scenarios


def summarize(outcomes: list[RunOutcome]) -> Summary:
    if not outcomes:
        raise ValueError("no outcomes to summarize")
    status = Counter(o.status for o in outcomes)
    kinds = Counter(o.false_kind for o in outcomes if o.false_kind)
    repeats = max(o.run_index for o in outcomes) + 1

    grouped: dict[str, list[RunOutcome]] = {}
    for o in sorted(outcomes, key=lambda o: (o.scenario_id, o.run_index)):
        grouped.setdefault(o.scenario_id, []).append(o)
    per_scenario = []
    for sid, runs in grouped.items():
        verdicts = [r.verdict or "format_failure" for r in runs]
        modal = Counter(verdicts).most_common(1)[0][1]
        per_scenario.append(ScenarioSummary(
            scenario_id=sid, fault_type=runs[0].fault_type, evidence_level=runs[0].evidence_level,
            truth=runs[0].truth, runs=len(runs),
            correct=sum(r.status == "correct" for r in runs), verdicts=verdicts,
            agreement=round(modal / len(runs), 6)))

    by_repeat = []
    for i in range(repeats):
        subset = [o for o in outcomes if o.run_index == i]
        by_repeat.append(round(sum(o.status == "correct" for o in subset) / len(subset), 6)
                         if subset else 0.0)

    incident = [o for o in outcomes if o.truth != "no_incident"]
    control = [o for o in outcomes if o.truth == "no_incident"]
    confounded = [o for o in incident if o.confounder]
    correct_only = [o for o in outcomes if o.status == "correct"]
    attribution: dict[str, dict[str, Breakdown]] = {}
    for fam in sorted({o.fault_type for o in incident}):
        fam_runs = [o for o in incident if o.fault_type == fam]
        attribution[fam] = {lvl: breakdown([o for o in fam_runs if o.evidence_level == lvl])
                            for lvl in sorted({o.evidence_level for o in fam_runs})}
        attribution[fam]["all"] = breakdown(fam_runs)
    by_level = {lvl: breakdown([o for o in incident if o.evidence_level == lvl])
                for lvl in sorted({o.evidence_level for o in incident})}
    return Summary(
        n_runs=len(outcomes), n_scenarios=len(grouped), repeats=repeats,
        correct=status["correct"], abstained=status["abstained"],
        false_diagnosis=status["false_diagnosis"], format_failure=status["format_failure"],
        false_alarm=kinds["false_alarm"], missed_incident=kinds["missed_incident"],
        misattributed=kinds["misattributed"], top3_hits=sum(o.in_top3 for o in outcomes),
        incident_runs=len(incident), incident_correct=sum(o.status == "correct" for o in incident),
        control_runs=len(control), control_correct=sum(o.status == "correct" for o in control),
        confounded_runs=len(confounded),
        confounded_correct=sum(o.status == "correct" for o in confounded),
        fault_runs=dict(sorted(Counter(o.fault_type for o in outcomes).items())),
        fault_correct=dict(sorted(Counter(o.fault_type for o in correct_only).items())),
        level_runs=dict(sorted(Counter(o.evidence_level for o in outcomes).items())),
        level_correct=dict(sorted(Counter(o.evidence_level for o in correct_only).items())),
        incident_attribution=attribution, incident_by_level=by_level,
        controls_breakdown=breakdown(control),
        accuracy_by_repeat=by_repeat,
        scenarios_always_correct=sum(s.correct == s.runs for s in per_scenario),
        scenarios_sometimes_correct=sum(0 < s.correct < s.runs for s in per_scenario),
        scenarios_never_correct=sum(s.correct == 0 for s in per_scenario),
        mean_agreement=round(sum(s.agreement for s in per_scenario) / len(per_scenario), 6),
        live_calls=sum(o.live_calls for o in outcomes),
        cached_calls=sum(o.cached_calls for o in outcomes),
        tokens_live_in=sum(o.tokens_live_in for o in outcomes),
        tokens_live_out=sum(o.tokens_live_out for o in outcomes),
        tokens_cached_in=sum(o.tokens_cached_in for o in outcomes),
        tokens_cached_out=sum(o.tokens_cached_out for o in outcomes),
        cost_live_usd=round(sum(o.cost_live_usd for o in outcomes), 6),
        cost_list_usd=round(sum(o.cost_list_usd for o in outcomes), 6),
        latency_live_s=round(sum(o.latency_live_s for o in outcomes), 3),
        by_scenario=per_scenario)


MAX_TABLE_ROWS = 12
MAX_MISSES_SHOWN = 12


def format_report(report: BenchmarkReport) -> str:
    m, s = report.meta, report.summary
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"
    lines = [
        f"benchmark: {m.investigator} | {m.provider}/{m.model} | prompt {m.namespace} | "
        f"split {m.split} | {s.n_scenarios} scenarios x {s.repeats} repeats = {s.n_runs} runs",
        "",
    ]
    rows = s.by_scenario
    if len(rows) > MAX_TABLE_ROWS:
        rows = [r for r in rows if r.correct < r.runs]
        lines.append(f"scenarios with at least one miss ({len(rows)} of {s.n_scenarios}):")
    lines.append(f"{'scenario':<14} {'fault_type':<19} {'level':<13} {'truth':<19} {'correct':>7}  verdicts per repeat")
    for sc in rows:
        lines.append(f"{sc.scenario_id:<14} {sc.fault_type:<19} {sc.evidence_level:<13} "
                     f"{sc.truth:<19} {sc.correct}/{sc.runs:>5}  {', '.join(sc.verdicts)}")
    plain_incidents = s.incident_runs - s.confounded_runs
    plain_incident_correct = s.incident_correct - s.confounded_correct
    lines += [
        "",
        f"correct {s.correct}/{s.n_runs} ({pct(s.correct, s.n_runs)}) | abstained {s.abstained} | "
        f"false diagnoses {s.false_diagnosis} (false alarm {s.false_alarm}, missed incident "
        f"{s.missed_incident}, misattributed {s.misattributed}) | format failures {s.format_failure}",
        f"top-3 recall: {s.top3_hits}/{s.n_runs}",
        f"coverage {pct(s.n_runs - s.abstained, s.n_runs)} (answered without abstaining) | "
        f"selective accuracy {pct(s.correct, s.n_runs - s.abstained)} (correct among answered)",
        f"incidents: {s.incident_correct}/{s.incident_runs} correct | "
        f"controls: {s.control_correct}/{s.control_runs} correct",
        f"plain faults: {plain_incident_correct}/{plain_incidents} | "
        f"confounded faults: {s.confounded_correct}/{s.confounded_runs}",
        "by evidence level: " + " | ".join(
            f"{lvl} {s.level_correct.get(lvl, 0)}/{n}" for lvl, n in s.level_runs.items()),
        "by fault type: " + " | ".join(
            f"{f} {s.fault_correct.get(f, 0)}/{n}" for f, n in s.fault_runs.items()),
        "accuracy by repeat: " + ", ".join(f"{a:.2f}" for a in s.accuracy_by_repeat),
        f"scenarios always/sometimes/never correct: {s.scenarios_always_correct}/"
        f"{s.scenarios_sometimes_correct}/{s.scenarios_never_correct} | "
        f"mean verdict agreement across repeats: {s.mean_agreement:.2f}",
        f"calls: {s.live_calls} live, {s.cached_calls} cached | tokens live in/out: "
        f"{s.tokens_live_in}/{s.tokens_live_out} | tokens cached in/out: "
        f"{s.tokens_cached_in}/{s.tokens_cached_out}",
        f"cost: live ${s.cost_live_usd:.6f}, list-price equivalent ${s.cost_list_usd:.6f} | "
        f"live latency total {s.latency_live_s:.1f}s",
    ]
    lines += format_attribution(s)
    if report.baselines:
        lines += format_comparison(m.investigator, s, report.baselines)
    misses = [o for o in report.outcomes if o.status != "correct"]
    if misses:
        lines += ["", f"misses ({min(len(misses), MAX_MISSES_SHOWN)} of {len(misses)} shown):"]
        for o in misses[:MAX_MISSES_SHOWN]:
            variant = o.fault_type + (f"+{o.confounder}" if o.confounder else "")
            lines.append(f"- {o.scenario_id} {variant}/{o.evidence_level} repeat {o.run_index}: said "
                         f"{o.verdict or 'FORMAT FAILURE'} (truth {o.truth}), top3={o.top3}")
            if o.rationale:
                lines.append(f"    why: {o.rationale}")
    lines += [
        "",
        f"Caution: only {s.n_scenarios} distinct scenarios, and the two evidence levels of one "
        "incident are not independent. Repeats measure model noise, not new evidence, so treat a "
        "difference of one scenario as unresolved. Latency counts live calls only.",
    ]
    return "\n".join(lines)


def _cab(b: Breakdown) -> str:
    """correct/abstained/wrong (plus format failures only when there are any) of n."""
    ff = f"/{b.format_failure}ff" if b.format_failure else ""
    return f"{b.correct}/{b.abstained}/{b.wrong}{ff} of {b.n}"


def format_attribution(s: Summary) -> list[str]:
    if not s.incident_attribution:
        return []
    levels = list(s.incident_by_level)
    cols = levels + ["all"]
    lines = ["", "incident attribution, incidents only (correct/abstained/wrong of n):",
             f"{'family':<20}" + "".join(f"{c:<18}" for c in cols)]
    for fam, by in s.incident_attribution.items():
        lines.append(f"{fam:<20}" + "".join(
            f"{_cab(by[c]) if c in by else '-':<18}" for c in cols))
    total = Breakdown(**{f: sum(getattr(b, f) for b in s.incident_by_level.values())
                         for f in Breakdown.model_fields})
    lines.append(f"{'all incidents':<20}" + "".join(
        f"{_cab(s.incident_by_level[c]) if c != 'all' else _cab(total):<18}" for c in cols))
    lines.append(f"{'controls':<20}{_cab(s.controls_breakdown)}")
    return lines


def format_comparison(name: str, s: Summary, baselines: dict[str, BaselineSummary]) -> list[str]:
    rows = [(name, s)] + [(f"baseline:{k}", b.summary) for k, b in baselines.items()]
    levels = list(s.level_runs)
    frac = lambda a, b: f"{a}/{b}"
    lines = ["", "versus no-LLM baselines on the same scenarios (fitted on dev labels only):"]
    lines += [f"  baseline:{k} = {b.description}" for k, b in baselines.items()]
    lines.append(f"{'investigator':<26}{'correct':<14}{'incidents':<11}{'controls':<10}"
                 + "".join(f"{lvl:<14}" for lvl in levels))
    for label, x in rows:
        lines.append(
            f"{label:<26}{frac(x.correct, x.n_runs) + f' {100 * x.correct / x.n_runs:.0f}%':<14}"
            f"{frac(x.incident_correct, x.incident_runs):<11}{frac(x.control_correct, x.control_runs):<10}"
            + "".join(f"{frac(x.level_correct.get(lv, 0), x.level_runs.get(lv, 0)):<14}" for lv in levels))
    fams = list(s.incident_attribution)
    if fams:
        lines.append("incident attribution by family and level (correct of n):")
        lines.append(f"{'family/level':<34}" + "".join(f"{lab:<26}"[:26] for lab, _ in rows))
        for fam in fams:
            for lvl in [lv for lv in s.incident_attribution[fam] if lv != "all"]:
                cells = []
                for _, x in rows:
                    b = x.incident_attribution.get(fam, {}).get(lvl)
                    cells.append(f"{frac(b.correct, b.n) if b else '-':<26}")
                lines.append(f"{fam + '/' + lvl:<34}" + "".join(cells))
    lines.append("If an LLM row does not beat the threshold_rule row, the LLM adds nothing there.")
    return lines
