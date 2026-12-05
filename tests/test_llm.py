import pytest
from pydantic import BaseModel

from investigator.llm.cache import CacheMiss, CacheMode, DiskCache, cache_key
from investigator.llm.client import (
    CallBudgetExceeded,
    LLMClient,
    StructuredOutputError,
    extract_json,
)
from investigator.llm.fake import FakeProvider
from investigator.llm.types import LLMRequest, Message, RateLimitError


def req(text: str = "hello", **kw) -> LLMRequest:
    return LLMRequest(model="m1", messages=[Message(role="user", content=text)], **kw)


class Verdict(BaseModel):
    label: str
    confidence: float


GOOD = '{"label": "retrieval_depth", "confidence": 0.8}'


def test_cache_key_is_stable_and_sensitive_to_everything_that_matters():
    base = cache_key("p", req())
    assert base == cache_key("p", req())
    assert base != cache_key("other", req())
    assert base != cache_key("p", req("bye"))
    assert base != cache_key("p", req(temperature=0.7))
    assert base != cache_key("p", req(max_tokens=5))
    assert base != cache_key("p", req(), run_index=1)
    assert base != cache_key("p", req(), namespace="l0-v2")
    assert base != cache_key("p", LLMRequest(model="m2", messages=req().messages))


def test_read_write_mode_calls_provider_once_then_hits_cache(tmp_path):
    provider = FakeProvider(["hi"])
    client = LLMClient(provider, DiskCache(tmp_path))
    r1, rec1 = client.complete(req())
    r2, rec2 = client.complete(req())
    assert len(provider.calls) == 1
    assert r1 == r2 and not rec1.cached and rec2.cached
    assert rec2.input_tokens == rec1.input_tokens and rec2.latency_s == 0.0


def test_cache_persists_across_client_instances(tmp_path):
    LLMClient(FakeProvider(["hi"]), DiskCache(tmp_path)).complete(req())
    second = FakeProvider([])  # would fail if called
    _, rec = LLMClient(second, DiskCache(tmp_path)).complete(req())
    assert rec.cached and second.calls == []


def test_replay_mode_never_calls_the_provider(tmp_path):
    LLMClient(FakeProvider(["hi"]), DiskCache(tmp_path)).complete(req())
    provider = FakeProvider([])
    replay = LLMClient(provider, DiskCache(tmp_path), mode=CacheMode.REPLAY)
    assert replay.complete(req())[0].text == "hi"
    with pytest.raises(CacheMiss):
        replay.complete(req("something never recorded"))
    assert provider.calls == []


def test_record_mode_always_calls_and_overwrites(tmp_path):
    cache = DiskCache(tmp_path)
    LLMClient(FakeProvider(["old"]), cache).complete(req())
    provider = FakeProvider(["new"])
    LLMClient(provider, cache, mode=CacheMode.RECORD).complete(req())
    assert len(provider.calls) == 1
    replay = LLMClient(FakeProvider([]), cache, mode=CacheMode.REPLAY)
    assert replay.complete(req())[0].text == "new"


def test_run_index_records_separate_samples(tmp_path):
    provider = FakeProvider(["first", "second"])
    client = LLMClient(provider, DiskCache(tmp_path))
    assert client.complete(req(), run_index=0)[0].text == "first"
    assert client.complete(req(), run_index=1)[0].text == "second"
    assert client.complete(req(), run_index=0)[0].text == "first"  # still cached
    assert len(provider.calls) == 2


def test_corrupt_cache_entry_is_treated_as_a_miss(tmp_path):
    cache = DiskCache(tmp_path)
    (tmp_path / f"{cache_key('fake', req())}.json").write_text("{not json")
    provider = FakeProvider(["fresh"])
    assert LLMClient(provider, cache).complete(req())[0].text == "fresh"


def test_live_call_budget_counts_misses_not_hits(tmp_path):
    client = LLMClient(FakeProvider(["a", "b", "c"]), DiskCache(tmp_path), max_live_calls=2)
    client.complete(req("1"))
    client.complete(req("1"))  # cache hit, free
    client.complete(req("2"))
    with pytest.raises(CallBudgetExceeded):
        client.complete(req("3"))
    assert client.live_calls == 2


def test_rate_limit_backoff_then_success_and_attempts_count_toward_budget():
    sleeps: list[float] = []
    provider = FakeProvider([RateLimitError(), RateLimitError(retry_after=7), "ok"])
    client = LLMClient(provider, sleep=sleeps.append)
    assert client.complete(req())[0].text == "ok"
    assert sleeps == [1, 7]
    assert client.live_calls == 3


def test_rate_limit_gives_up_after_bounded_retries():
    provider = FakeProvider([RateLimitError()] * 10)
    client = LLMClient(provider, max_rate_limit_retries=2, sleep=lambda s: None)
    with pytest.raises(RateLimitError):
        client.complete(req())
    assert len(provider.calls) == 3


def test_cost_estimate_uses_per_million_pricing():
    provider = FakeProvider(["x" * 400])
    client = LLMClient(provider, pricing={"m1": (1.0, 2.0)})
    _, rec = client.complete(LLMRequest(model="m1", messages=[Message(role="user", content="y" * 400)]))
    assert rec.est_cost_usd == pytest.approx((rec.input_tokens * 1.0 + rec.output_tokens * 2.0) / 1e6)
    free = LLMClient(FakeProvider(["x"]))
    assert free.complete(req())[1].est_cost_usd == 0.0


def test_extract_json_handles_fences_and_chatter():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here you go: {"a": 1} Hope that helps.') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_structured_output_parses_valid_reply():
    client = LLMClient(FakeProvider([f"```json\n{GOOD}\n```"]))
    verdict, records = client.complete_structured(req(), Verdict)
    assert verdict.label == "retrieval_depth" and len(records) == 1


def test_structured_output_repairs_with_the_error_and_counts_every_attempt():
    provider = FakeProvider(["not json at all", '{"label": "x"}', GOOD])
    client = LLMClient(provider)
    verdict, records = client.complete_structured(req(), Verdict)
    assert verdict.confidence == 0.8 and len(records) == 3
    assert "not valid" in provider.calls[1].messages[-1].content
    assert provider.calls[2].messages[-2].content == '{"label": "x"}'


def test_structured_output_gives_up_but_reports_tokens_spent():
    client = LLMClient(FakeProvider(["bad"] * 3))
    with pytest.raises(StructuredOutputError) as exc:
        client.complete_structured(req(), Verdict, max_repairs=2)
    assert len(exc.value.records) == 3

def test_budget_error_explains_the_rate_limit_that_caused_it():
    provider = FakeProvider([RateLimitError("HTTP 429: upstream busy")] * 5)
    client = LLMClient(provider, max_live_calls=3, max_rate_limit_retries=5, sleep=lambda s: None)
    with pytest.raises(CallBudgetExceeded, match="upstream busy"):
        client.complete(req())
    assert client.live_calls == 3


def test_structured_failure_shows_the_last_reply():
    client = LLMClient(FakeProvider(["Sure! Here is my answer"] * 3))
    with pytest.raises(StructuredOutputError, match="Sure! Here is my answer"):
        client.complete_structured(req(), Verdict, max_repairs=2)
