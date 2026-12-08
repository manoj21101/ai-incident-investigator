import pytest

from benchmark.faults import build_scenario
from benchmark.tiny_world import tiny_world
from investigator.base import InvestigationResult
from investigator.diagnosis import Diagnosis
from investigator.llm.types import CallRecord
from investigator.scoring import (
    BenchmarkReport,
    RunMeta,
    format_report,
    score_run,
    summarize,
)

WORLD = tiny_world()


def scenario(fault: str):
    return build_scenario(fault, WORLD)


def diag(verdict: str, causes: list[str] | None = None) -> Diagnosis:
    causes = causes or [verdict]
    hyps = [{"cause": c, "confidence": round(0.9 - 0.1 * i, 2), "evidence": []}
            for i, c in enumerate(causes)]
    return Diagnosis.model_validate({"verdict": verdict, "hypotheses": hyps, "summary": "x"})


def rec(cached=False, cost=0.001, lat=1.5) -> CallRecord:
    return CallRecord(provider="p", model="m", cached=cached, input_tokens=100, output_tokens=20,
                      latency_s=0.0 if cached else lat, est_cost_usd=cost)


def result(d, records=None, error=None) -> InvestigationResult:
    return InvestigationResult(diagnosis=d, error=error, records=records or [rec()])


def test_correct_answers_for_an_incident_and_a_control():
    a = score_run(scenario("retrieval_depth"), result(diag("retrieval_depth")), 0)
    assert a.status == "correct" and a.false_kind is None and a.in_top3 and a.truth == "retrieval_depth"
    b = score_run(scenario("no_fault"), result(diag("no_incident")), 0)
    assert b.status == "correct" and b.truth == "no_incident"
    c = score_run(scenario("red_herring"), result(diag("no_incident")), 0)
    assert c.status == "correct" and c.fault_type == "red_herring"


def test_false_diagnosis_kinds():
    alarm = score_run(scenario("red_herring"), result(diag("missing_document")), 0)
    assert (alarm.status, alarm.false_kind) == ("false_diagnosis", "false_alarm")
    missed = score_run(scenario("missing_document"), result(diag("no_incident")), 0)
    assert (missed.status, missed.false_kind) == ("false_diagnosis", "missed_incident")
    wrong = score_run(scenario("missing_document"), result(diag("retrieval_depth")), 0)
    assert (wrong.status, wrong.false_kind) == ("false_diagnosis", "misattributed")


def test_abstention_is_neither_correct_nor_a_false_diagnosis():
    d = diag("inconclusive", ["inconclusive"])
    o = score_run(scenario("missing_document"), result(d), 0)
    assert o.status == "abstained" and o.false_kind is None and not o.in_top3


def test_top3_counts_the_truth_anywhere_in_the_hypotheses():
    d = diag("retrieval_depth", ["retrieval_depth", "missing_document"])
    o = score_run(scenario("missing_document"), result(d), 0)
    assert o.status == "false_diagnosis" and o.in_top3
    abstain = diag("inconclusive", ["stale_index", "missing_document"])
    assert score_run(scenario("missing_document"), result(abstain), 0).in_top3


def test_format_failure_is_scored_and_its_tokens_still_count():
    r = result(None, records=[rec(), rec(), rec()], error="no valid structured output")
    o = score_run(scenario("missing_document"), r, 0)
    assert o.status == "format_failure" and o.verdict is None and o.top3 == []
    assert o.error and o.live_calls == 3 and o.tokens_live_in == 300


def test_live_and_cached_calls_are_accounted_separately():
    r = result(diag("retrieval_depth"),
               records=[rec(False, cost=0.002, lat=2.0), rec(True, cost=0.002)])
    o = score_run(scenario("retrieval_depth"), r, 0)
    assert (o.live_calls, o.cached_calls) == (1, 1)
    assert (o.tokens_live_in, o.tokens_cached_in) == (100, 100)
    assert o.cost_live_usd == 0.002 and o.cost_list_usd == 0.004 and o.latency_live_s == 2.0


def make_outcomes():
    depth, nofault, missing = scenario("retrieval_depth"), scenario("no_fault"), scenario("missing_document")
    plan = [
        (0, depth, "retrieval_depth"), (0, nofault, "no_incident"), (0, missing, "retrieval_depth"),
        (1, depth, "retrieval_depth"), (1, nofault, "retrieval_depth"), (1, missing, "missing_document"),
    ]
    return [score_run(s, result(diag(v)), i) for i, s, v in plan]


def test_summary_counts_and_invariants():
    s = summarize(make_outcomes())
    assert (s.n_runs, s.n_scenarios, s.repeats) == (6, 3, 2)
    assert s.correct == 4 and s.false_diagnosis == 2 and s.abstained == 0 and s.format_failure == 0
    assert s.correct + s.abstained + s.false_diagnosis + s.format_failure == s.n_runs
    assert (s.false_alarm, s.missed_incident, s.misattributed) == (1, 0, 1)
    assert (s.incident_runs, s.incident_correct, s.control_runs, s.control_correct) == (4, 3, 2, 1)
    assert s.accuracy_by_repeat == [0.666667, 0.666667]
    assert (s.scenarios_always_correct, s.scenarios_sometimes_correct, s.scenarios_never_correct) == (1, 2, 0)
    assert s.mean_agreement == pytest.approx(0.666667, abs=1e-6)
    assert s.top3_hits == 4 and s.live_calls == 6 and s.cached_calls == 0


def test_summary_rejects_empty_input():
    with pytest.raises(ValueError):
        summarize([])


def test_report_text_has_the_key_lines_and_the_caution():
    outcomes = make_outcomes()
    meta = RunMeta(investigator="l0", provider="gemini", model="m", namespace="l0-v1", repeats=2,
                   scenario_ids=sorted({o.scenario_id for o in outcomes}))
    report = BenchmarkReport(meta=meta, summary=summarize(outcomes), outcomes=outcomes)
    text = format_report(report)
    assert "correct 4/6 (66.7%)" in text and "false alarm 1" in text
    assert "incidents: 3/4 correct | controls: 1/2 correct" in text
    assert "Caution: only 3 distinct scenarios" in text
    for o in outcomes:
        assert o.scenario_id in text
    assert BenchmarkReport.model_validate_json(report.model_dump_json()) == report


def test_summary_and_report_break_accuracy_down_by_evidence_level():
    full = build_scenario("retrieval_depth", WORLD)
    hidden = build_scenario("retrieval_depth", WORLD, level="metrics_only")
    outcomes = [score_run(full, result(diag("retrieval_depth")), 0),
                score_run(hidden, result(diag("no_incident")), 0)]
    assert [o.evidence_level for o in outcomes] == ["full", "metrics_only"]
    s = summarize(outcomes)
    assert s.level_runs == {"full": 1, "metrics_only": 1}
    assert s.level_correct == {"full": 1}
    meta = RunMeta(investigator="l0", provider="p", model="m", namespace="n", repeats=1,
                   scenario_ids=[o.scenario_id for o in outcomes])
    text = format_report(BenchmarkReport(meta=meta, summary=s, outcomes=outcomes))
    assert "by evidence level: full 1/1 | metrics_only 0/1" in text


def test_outcomes_keep_the_rationale_and_confounder_and_summaries_break_them_down():
    plain = build_scenario("retrieval_depth", WORLD)
    confounded = build_scenario("retrieval_depth", WORLD, confounder="chunk128")
    d = diag("retrieval_depth")
    wrong = diag("missing_document")
    outcomes = [score_run(plain, result(d), 0), score_run(confounded, result(wrong), 0)]
    assert outcomes[0].rationale == "x" and outcomes[1].confounder == "chunk128"
    s = summarize(outcomes)
    assert (s.confounded_runs, s.confounded_correct) == (1, 0)
    assert s.fault_runs == {"retrieval_depth": 2} and s.fault_correct == {"retrieval_depth": 1}
    meta = RunMeta(investigator="l0", provider="p", model="m", namespace="n", repeats=1, split="dev",
                   scenario_ids=[o.scenario_id for o in outcomes])
    text = format_report(BenchmarkReport(meta=meta, summary=s, outcomes=outcomes))
    assert "split dev" in text and "plain faults: 1/1 | confounded faults: 0/1" in text
    assert "by fault type: retrieval_depth 1/2" in text
    assert "retrieval_depth+chunk128/full repeat 0: said missing_document (truth retrieval_depth)" in text
    assert "why: x" in text


def test_a_long_report_lists_only_the_scenarios_with_misses():
    faults = ["no_fault", "red_herring", "retrieval_depth", "missing_document", "embedding_mismatch"]
    outcomes = []
    for _i, level in enumerate(["full", "metrics_only"]):
        for fault in faults:
            sc = build_scenario(fault, WORLD, level=level)
            truth = "no_incident" if fault in ("no_fault", "red_herring") else fault
            wrong = fault == "missing_document" and level == "metrics_only"
            outcomes.append(score_run(sc, result(diag("retrieval_depth" if wrong else truth)), 0))
    padding = [outcomes[0].model_copy(update={"scenario_id": f"inc-pad{j:05d}"}) for j in range(5)]
    outcomes += padding  # push the scenario count above the table limit
    s = summarize(outcomes)
    assert s.n_scenarios > 12
    meta = RunMeta(investigator="l0", provider="p", model="m", namespace="n", repeats=1,
                   scenario_ids=[o.scenario_id for o in outcomes])
    text = format_report(BenchmarkReport(meta=meta, summary=s, outcomes=outcomes))
    assert "scenarios with at least one miss (1 of 15)" in text
    table = text.split("\n\n")[1]  # the block between the title line and the summary lines
    missed = next(o for o in outcomes if o.status != "correct")
    assert missed.scenario_id in table and "inc-pad" not in table


def test_breakdown_buckets_are_exclusive_and_cover_every_incident_run():
    outcomes = [
        score_run(scenario("retrieval_depth"), result(diag("retrieval_depth")), 0),
        score_run(scenario("retrieval_depth"), result(diag("inconclusive", ["missing_document"])), 0),
        score_run(scenario("retrieval_depth"), result(diag("missing_document")), 0),
        score_run(scenario("retrieval_depth"), result(None, error="bad json"), 0),
        score_run(scenario("no_fault"), result(diag("no_incident")), 0),
    ]
    s = summarize(outcomes)
    b = s.incident_attribution["retrieval_depth"]["all"]
    assert (b.n, b.correct, b.abstained, b.wrong, b.format_failure) == (4, 1, 1, 1, 1)
    assert "no_fault" not in s.incident_attribution  # controls are not attribution
    assert s.controls_breakdown.n == 1 and s.controls_breakdown.correct == 1
    assert s.incident_by_level["full"] == b
    text = format_report(BenchmarkReport(
        meta=RunMeta(investigator="l0", provider="p", model="m", namespace="n", repeats=1,
                     scenario_ids=[]), summary=s, outcomes=outcomes))
    assert "1/1/1/1ff of 4" in text and "versus no-LLM baselines" not in text


def test_old_reports_without_breakdowns_still_load():
    outcomes = [score_run(scenario("no_fault"), result(diag("no_incident")), 0)]
    meta = RunMeta(investigator="l0", provider="p", model="m", namespace="n", repeats=1, scenario_ids=[])
    raw = BenchmarkReport(meta=meta, summary=summarize(outcomes), outcomes=outcomes).model_dump()
    for key in ("incident_attribution", "incident_by_level", "controls_breakdown"):
        raw["summary"].pop(key)
    raw.pop("baselines")
    assert BenchmarkReport.model_validate(raw).baselines == {}


def test_report_shows_coverage_and_selective_accuracy():
    outcomes = [score_run(scenario("retrieval_depth"), result(diag("retrieval_depth")), 0),
                score_run(scenario("missing_document"), result(diag("inconclusive", ["retrieval_depth"])), 0)]
    meta = RunMeta(investigator="l0", provider="p", model="m", namespace="n", repeats=1, scenario_ids=[])
    text = format_report(BenchmarkReport(meta=meta, summary=summarize(outcomes), outcomes=outcomes))
    assert "coverage 50.0%" in text and "selective accuracy 100.0%" in text
