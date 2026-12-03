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
    created_at: str | None = None


class RunOutcome(BaseModel):
    scenario_id: str
    fault_type: str
    truth: str
    evidence_level: str = "full"
    run_index: int
    verdict: str | None  # None when the model never produced valid output
    top3: list[str]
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
        evidence_level=scenario.evidence_level, run_index=run_index, verdict=verdict, top3=top3, status=status, false_kind=false_kind,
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
    accuracy_by_repeat: list[float]
    scenarios_always_correct: int
    scenarios_sometimes_correct: int
    scenarios_never_correct: int
    mean_agreement: float
    level_runs: dict[str, int] = {}
    level_correct: dict[str, int] = {}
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


class BenchmarkReport(BaseModel):
    meta: RunMeta
    summary: Summary
    outcomes: list[RunOutcome]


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
    return Summary(
        n_runs=len(outcomes), n_scenarios=len(grouped), repeats=repeats,
        correct=status["correct"], abstained=status["abstained"],
        false_diagnosis=status["false_diagnosis"], format_failure=status["format_failure"],
        false_alarm=kinds["false_alarm"], missed_incident=kinds["missed_incident"],
        misattributed=kinds["misattributed"], top3_hits=sum(o.in_top3 for o in outcomes),
        incident_runs=len(incident), incident_correct=sum(o.status == "correct" for o in incident),
        control_runs=len(control), control_correct=sum(o.status == "correct" for o in control),
        accuracy_by_repeat=by_repeat,
        scenarios_always_correct=sum(s.correct == s.runs for s in per_scenario),
        scenarios_sometimes_correct=sum(0 < s.correct < s.runs for s in per_scenario),
        scenarios_never_correct=sum(s.correct == 0 for s in per_scenario),
        mean_agreement=round(sum(s.agreement for s in per_scenario) / len(per_scenario), 6),
        level_runs=dict(sorted(Counter(o.evidence_level for o in outcomes).items())),
        level_correct=dict(sorted(Counter(o.evidence_level for o in outcomes
                                          if o.status == "correct").items())),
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


def format_report(report: BenchmarkReport) -> str:
    m, s = report.meta, report.summary
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"
    lines = [
        f"benchmark: {m.investigator} | {m.provider}/{m.model} | prompt {m.namespace} | "
        f"{s.n_scenarios} scenarios x {s.repeats} repeats = {s.n_runs} runs",
        "",
        f"{'scenario':<14} {'fault_type':<19} {'level':<13} {'truth':<19} {'correct':>7}  verdicts per repeat",
    ]
    for sc in s.by_scenario:
        lines.append(f"{sc.scenario_id:<14} {sc.fault_type:<19} {sc.evidence_level:<13} {sc.truth:<19} "
                     f"{sc.correct}/{sc.runs:>5}  {', '.join(sc.verdicts)}")
    lines += [
        "",
        f"correct {s.correct}/{s.n_runs} ({pct(s.correct, s.n_runs)}) | abstained {s.abstained} | "
        f"false diagnoses {s.false_diagnosis} (false alarm {s.false_alarm}, missed incident "
        f"{s.missed_incident}, misattributed {s.misattributed}) | format failures {s.format_failure}",
        f"top-3 recall: {s.top3_hits}/{s.n_runs}",
        f"incidents: {s.incident_correct}/{s.incident_runs} correct | "
        f"controls: {s.control_correct}/{s.control_runs} correct",
        "by evidence level: " + " | ".join(
            f"{lvl} {s.level_correct.get(lvl, 0)}/{n}" for lvl, n in s.level_runs.items()),
        "accuracy by repeat: " + ", ".join(f"{a:.2f}" for a in s.accuracy_by_repeat),
        f"scenarios always/sometimes/never correct: {s.scenarios_always_correct}/"
        f"{s.scenarios_sometimes_correct}/{s.scenarios_never_correct} | "
        f"mean verdict agreement across repeats: {s.mean_agreement:.2f}",
        f"calls: {s.live_calls} live, {s.cached_calls} cached | tokens live in/out: "
        f"{s.tokens_live_in}/{s.tokens_live_out} | tokens cached in/out: "
        f"{s.tokens_cached_in}/{s.tokens_cached_out}",
        f"cost: live ${s.cost_live_usd:.6f}, list-price equivalent ${s.cost_list_usd:.6f} | "
        f"live latency total {s.latency_live_s:.1f}s",
        "",
        f"Caution: only {s.n_scenarios} distinct scenarios. Repeats measure model noise, not new "
        "evidence, so treat a difference of one scenario as unresolved. Latency counts live calls only.",
    ]
    return "\n".join(lines)
