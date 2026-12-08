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


# --- prompt versions (step 4) ---------------------------------------------------------------
from investigator.l0 import VERSIONS, system_prompt_v2  # noqa: E402


def metrics_only_evidence():
    return build_scenario("retrieval_depth", tiny_world(), level="metrics_only").evidence


def test_l0_v1_messages_are_unchanged_by_the_new_versions():
    ev = metrics_only_evidence()
    assert build_messages(ev) == build_messages(ev, "l0-v1")
    assert build_messages(ev, "l0-v1")[0].content == system_prompt(True)


def test_l0_v2_changes_only_the_withheld_note_and_the_hypothesis_rule():
    v1, v2 = system_prompt(True), system_prompt_v2(True)
    assert "Do not guess" in v1 and "Do not guess" not in v2
    assert "never inconclusive" in v2 and "never inconclusive" not in v1
    for label in ROOT_CAUSES:
        assert label in v2
    assert "COMPUTED MEASUREMENTS" not in v2 and "COMPUTED MEASUREMENTS" in system_prompt_v2(True, True)


def test_only_the_l1_version_appends_measurements_after_the_evidence_fence():
    ev = metrics_only_evidence()
    plain = build_messages(ev, "l0-v2")[1].content
    with_l1 = build_messages(ev, "l0-v2-l1")[1].content
    assert "COMPUTED MEASUREMENTS" not in plain
    assert with_l1.startswith(plain) and with_l1.index("COMPUTED MEASUREMENTS") > with_l1.index(FENCE_CLOSE)


def test_each_version_has_its_own_cache_namespace(tmp_path):
    provider = FakeProvider([GOOD] * len(VERSIONS))
    client = LLMClient(provider, DiskCache(tmp_path))
    for v in VERSIONS:
        inv = L0Investigator(client, "m", version=v)
        assert inv.namespace == v and inv.investigate(evidence()).diagnosis is not None
    assert len(provider.calls) == len(VERSIONS)  # no version reused another's recording
    assert L0Investigator(client, "m").name == "l0"  # v1 keeps its report file names
    with pytest.raises(ValueError):
        L0Investigator(client, "m", version="l0-v9")


def test_l0_v3_adds_only_the_abstention_rule_to_l0_v2():
    ev = metrics_only_evidence()
    v2 = build_messages(ev, "l0-v2")[0].content
    v3 = build_messages(ev, "l0-v3")[0].content
    assert "Abstain (verdict inconclusive)" in v3 and "Abstain (verdict inconclusive)" not in v2
    assert v3.replace(next(ln for ln in v3.splitlines() if ln.startswith("- Abstain")) + "\n", "") == v2
    assert build_messages(ev, "l0-v3")[1].content == build_messages(ev, "l0-v2")[1].content
