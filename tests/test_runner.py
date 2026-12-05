import json
import re

import pytest

from benchmark.faults import FAULT_TYPES, build_scenario
from benchmark.schemas import IncidentEvidence
from benchmark.tiny_world import tiny_world
from investigator.base import InvestigationResult
from investigator.diagnosis import Diagnosis
from investigator.l0 import L0Investigator
from investigator.llm.cache import CacheMiss, DiskCache
from investigator.llm.client import CallBudgetExceeded, LLMClient
from investigator.llm.fake import FakeProvider
from investigator.llm.types import CallRecord, ProviderError
from investigator.runner import BenchmarkAborted, load_scenarios, run_benchmark
from investigator.scoring import summarize

WORLD = tiny_world()
SCENARIOS = sorted((build_scenario(f, WORLD) for f in FAULT_TYPES), key=lambda s: s.scenario_id)


def rule_based_llm(request) -> str:
    """A stand-in 'LLM' that reads the rendered evidence with simple rules."""
    text = request.messages[-1].content
    deltas = re.search(r"delta_recall=([+-][\d.]+) delta_mrr=([+-][\d.]+)", text)
    d_recall, d_mrr = float(deltas.group(1)), float(deltas.group(2))
    serving = next(ln for ln in text.splitlines() if ln.startswith("serving_config:"))
    query = re.search(r"query_embedder: (\S+)", text).group(1)
    index = re.search(r"\nindex: .*? embedder=(\S+)", text).group(1)
    if d_recall > -0.10 and d_mrr > -0.10:
        cause = "no_incident"
    elif " top_k=1 " in serving:
        cause = "retrieval_depth"
    elif query != index:
        cause = "embedding_mismatch"
    else:
        cause = "missing_document"
    return json.dumps({"verdict": cause, "summary": "rule based",
                       "hypotheses": [{"cause": cause, "confidence": 0.9, "evidence": ["metrics"]}]})


def diagnosis(cause: str = "no_incident") -> Diagnosis:
    return Diagnosis.model_validate({"verdict": cause, "summary": "x", "hypotheses": [
        {"cause": cause, "confidence": 0.9, "evidence": []}]})


def rec(cached: bool) -> CallRecord:
    return CallRecord(provider="p", model="m", cached=cached, input_tokens=10, output_tokens=5,
                      latency_s=0.0 if cached else 1.0, est_cost_usd=0.0)


class Scripted:
    name = "scripted"

    def __init__(self, behaviours=None):
        self.received: list = []
        self.run_indexes: list[int] = []
        self._behaviours = list(behaviours or [])

    def investigate(self, evidence, run_index=0):
        self.received.append(evidence)
        self.run_indexes.append(run_index)
        if self._behaviours:
            item = self._behaviours.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return InvestigationResult(diagnosis=diagnosis(), error=None, records=[rec(False)])


def test_loop_is_repeat_outer_and_the_investigator_sees_only_evidence():
    inv = Scripted()
    outcomes = run_benchmark(inv, SCENARIOS, repeats=2)
    assert len(outcomes) == len(SCENARIOS) * 2
    n = len(SCENARIOS)
    assert inv.run_indexes == [0] * n + [1] * n
    assert [o.scenario_id for o in outcomes[:n]] == [s.scenario_id for s in SCENARIOS]
    for received, scenario in zip(inv.received[:n], SCENARIOS):
        assert isinstance(received, IncidentEvidence) and received == scenario.evidence
        assert not hasattr(received, "label")


@pytest.mark.parametrize("cause", [ProviderError("HTTP 500"), CallBudgetExceeded("budget"), CacheMiss("miss")])
def test_infrastructure_errors_abort_without_being_scored(cause):
    ok = InvestigationResult(diagnosis=diagnosis(), error=None, records=[rec(False)])
    inv = Scripted([ok, ok, cause])
    with pytest.raises(BenchmarkAborted) as exc:
        run_benchmark(inv, SCENARIOS, repeats=2)
    assert len(exc.value.completed) == 2 and exc.value.total == len(SCENARIOS) * 2
    assert exc.value.cause is cause


def test_unexpected_bugs_are_not_swallowed():
    with pytest.raises(ValueError):
        run_benchmark(Scripted([ValueError("bug")]), SCENARIOS, repeats=1)


def test_pause_only_follows_runs_that_made_live_calls_and_progress_is_reported():
    live = InvestigationResult(diagnosis=diagnosis(), error=None, records=[rec(False)])
    cached = InvestigationResult(diagnosis=diagnosis(), error=None, records=[rec(True)])
    sleeps, seen = [], []
    run_benchmark(Scripted([live, cached, live]), SCENARIOS[:3], repeats=1, pause_s=2.5,
                  sleep=sleeps.append, progress=lambda done, total, o: seen.append((done, total)))
    assert sleeps == [2.5, 2.5] and seen == [(1, 3), (2, 3), (3, 3)]


def test_load_scenarios_sorted_and_strict(tmp_path):
    for s in SCENARIOS:
        (tmp_path / f"{s.scenario_id}.json").write_text(s.model_dump_json())
    (tmp_path / "notes.json").write_text("{}")  # ignored
    assert [s.scenario_id for s in load_scenarios(tmp_path)] == [s.scenario_id for s in SCENARIOS]
    with pytest.raises(ValueError, match="no scenario files"):
        load_scenarios(tmp_path / "empty_dir_that_does_not_exist")


def test_full_pipeline_with_l0_is_correct_and_the_second_run_is_free(tmp_path):
    def run():
        client = LLMClient(FakeProvider(rule_based_llm), DiskCache(tmp_path))
        return run_benchmark(L0Investigator(client, "m"), SCENARIOS, repeats=2), client

    first, client1 = run()
    s1 = summarize(first)
    assert s1.correct == s1.n_runs == 10 and s1.live_calls == 10 and client1.live_calls == 10
    assert s1.tokens_live_in > 0 and s1.cost_live_usd == 0.0

    second, client2 = run()
    s2 = summarize(second)
    assert client2.live_calls == 0 and s2.live_calls == 0 and s2.cached_calls == 10
    assert [o.verdict for o in second] == [o.verdict for o in first]
    assert s2.tokens_cached_in == s1.tokens_live_in


def test_load_scenarios_refuses_labels_that_violate_adr_004(tmp_path):
    good = next(s for s in SCENARIOS if s.label.fault_type == "no_fault")
    depth = next(s for s in SCENARIOS if s.label.fault_type == "retrieval_depth")
    bad = depth.model_copy(update={"label": depth.label.model_copy(update={"crosses_threshold": False})})
    (tmp_path / f"{good.scenario_id}.json").write_text(good.model_dump_json())
    (tmp_path / f"{bad.scenario_id}.json").write_text(bad.model_dump_json())
    with pytest.raises(ValueError, match="ADR 004") as exc:
        load_scenarios(tmp_path)
    assert bad.scenario_id in str(exc.value) and "benchmark.generate" in str(exc.value)
    assert len(load_scenarios(tmp_path, strict=False)) == 2


def test_load_scenarios_filters_by_split(tmp_path):
    for i, sc in enumerate(SCENARIOS):
        marked = sc.model_copy(update={"split": "test" if i == 0 else "dev"})
        (tmp_path / f"{sc.scenario_id}.json").write_text(marked.model_dump_json())
    assert len(load_scenarios(tmp_path)) == len(SCENARIOS)
    assert [s.split for s in load_scenarios(tmp_path, split="test")] == ["test"]
    assert len(load_scenarios(tmp_path, split="dev")) == len(SCENARIOS) - 1
    only_dev = tmp_path / "only_dev"
    only_dev.mkdir()
    (only_dev / f"{SCENARIOS[1].scenario_id}.json").write_text(SCENARIOS[1].model_dump_json())
    with pytest.raises(ValueError, match="no scenarios in split 'test'"):
        load_scenarios(only_dev, split="test")
