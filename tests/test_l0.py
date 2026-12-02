import json

import pytest

from benchmark.faults import build_scenario
from benchmark.tiny_world import tiny_world
from investigator.diagnosis import ROOT_CAUSES
from investigator.l0 import L0Investigator, build_messages, system_prompt
from investigator.llm.cache import DiskCache
from investigator.llm.client import LLMClient
from investigator.llm.fake import FakeProvider
from investigator.llm.types import ProviderError
from investigator.render import FENCE_CLOSE, FENCE_OPEN

GOOD = json.dumps({
    "verdict": "retrieval_depth",
    "hypotheses": [{"cause": "retrieval_depth", "confidence": 0.9, "evidence": ["serving_config"]}],
    "summary": "top_k is 1.",
})


def evidence():
    return build_scenario("retrieval_depth", tiny_world()).evidence


def test_prompt_contains_labels_rules_and_fenced_untrusted_evidence():
    system = system_prompt()
    for label in ROOT_CAUSES:
        assert label in system
    assert "untrusted" in system and "0.10" in system and "inconclusive" in system
    msgs = build_messages(evidence())
    assert [m.role for m in msgs] == ["system", "user"]
    assert FENCE_OPEN in msgs[1].content and FENCE_CLOSE in msgs[1].content


def test_prompt_does_not_leak_the_scenarios_ground_truth():
    scenario = build_scenario("missing_document", tiny_world())
    user = build_messages(scenario.evidence)[1].content
    assert scenario.label.root_cause not in user
    assert "fault_type" not in user and "root_cause" not in user


def test_l0_returns_a_parsed_diagnosis_and_records_the_call():
    provider = FakeProvider([GOOD])
    result = L0Investigator(LLMClient(provider), "m").investigate(evidence())
    assert result.error is None and result.diagnosis.verdict == "retrieval_depth"
    assert len(result.records) == 1 and result.records[0].input_tokens > 0
    request = provider.calls[0]
    assert request.temperature == 0.0 and request.model == "m"


def test_l0_repairs_invalid_output_and_counts_every_attempt():
    wrong_order = json.dumps({"verdict": "missing_document", "hypotheses": [
        {"cause": "retrieval_depth", "confidence": 0.9, "evidence": []}], "summary": "x"})
    provider = FakeProvider(["I think it is top_k", wrong_order, GOOD])
    result = L0Investigator(LLMClient(provider), "m").investigate(evidence())
    assert result.diagnosis is not None and len(result.records) == 3
    assert "verdict must equal" in provider.calls[2].messages[-1].content


def test_l0_model_format_failure_is_a_scoreable_result_not_an_exception():
    result = L0Investigator(LLMClient(FakeProvider(["nope"] * 3)), "m").investigate(evidence())
    assert result.diagnosis is None and "no valid structured output" in result.error
    assert len(result.records) == 3  # tokens spent on failures still count


def test_l0_infrastructure_errors_abort_instead_of_being_scored():
    client = LLMClient(FakeProvider([ProviderError("HTTP 500: upstream down")]))
    with pytest.raises(ProviderError):
        L0Investigator(client, "m").investigate(evidence())


def test_l0_runs_are_cached_and_run_index_separates_samples(tmp_path):
    provider = FakeProvider([GOOD, GOOD])
    l0 = L0Investigator(LLMClient(provider, DiskCache(tmp_path)), "m")
    l0.investigate(evidence(), run_index=0)
    again = l0.investigate(evidence(), run_index=0)
    assert again.records[0].cached and len(provider.calls) == 1
    l0.investigate(evidence(), run_index=1)
    assert len(provider.calls) == 2
