import email.message
import io
import os
import urllib.error
from unittest import mock

import pytest

from investigator.llm.env import load_env
from investigator.llm.providers import (
    GeminiProvider,
    OpenRouterProvider,
    make_provider,
    post_json,
)
from investigator.llm.types import LLMRequest, Message, ProviderError, RateLimitError


def request() -> LLMRequest:
    return LLMRequest(
        model="some-model",
        messages=[
            Message(role="system", content="be brief"),
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
            Message(role="user", content="again"),
        ],
        temperature=0.0,
        max_tokens=77,
    )


def test_openrouter_request_shape_and_parsing():
    seen = {}

    def post(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        return {"choices": [{"message": {"content": "yo"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3}}

    resp = OpenRouterProvider("KEY123", post=post).complete(request())
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"] == {"Authorization": "Bearer KEY123"}
    assert seen["payload"]["model"] == "some-model" and seen["payload"]["max_tokens"] == 77
    assert [m["role"] for m in seen["payload"]["messages"]] == ["system", "user", "assistant", "user"]
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ("yo", 11, 3)


def test_openrouter_estimates_tokens_when_usage_missing():
    post = lambda *a: {"choices": [{"message": {"content": "x" * 40}}]}
    resp = OpenRouterProvider("k", post=post).complete(request())
    assert resp.input_tokens > 0 and resp.output_tokens == 11


def test_openrouter_error_inside_http_200_body():
    rate = lambda *a: {"error": {"code": 429, "message": "slow down"}}
    with pytest.raises(RateLimitError):
        OpenRouterProvider("k", post=rate).complete(request())
    other = lambda *a: {"error": {"code": 502, "message": "upstream down"}}
    with pytest.raises(ProviderError, match="upstream down"):
        OpenRouterProvider("k", post=other).complete(request())
    with pytest.raises(ProviderError, match="unexpected response"):
        OpenRouterProvider("k", post=lambda *a: {"weird": 1}).complete(request())


def test_gemini_maps_roles_system_prompt_and_counts_thinking_tokens():
    seen = {}

    def post(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        return {"candidates": [{"content": {"parts": [{"text": "he"}, {"text": "llo"}]}}],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4,
                                  "thoughtsTokenCount": 20}}

    resp = GeminiProvider("KEY123", post=post).complete(request())
    assert seen["url"].endswith("/models/some-model:generateContent")
    assert "KEY123" not in seen["url"] and seen["headers"] == {"x-goog-api-key": "KEY123"}
    assert seen["payload"]["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert [c["role"] for c in seen["payload"]["contents"]] == ["user", "model", "user"]
    assert seen["payload"]["generationConfig"]["maxOutputTokens"] == 77
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ("hello", 9, 24)


def test_gemini_empty_or_blocked_replies_raise_helpful_errors():
    empty = lambda *a: {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}
    with pytest.raises(ProviderError, match="MAX_TOKENS"):
        GeminiProvider("k", post=empty).complete(request())
    blocked = lambda *a: {"promptFeedback": {"blockReason": "SAFETY"}}
    with pytest.raises(ProviderError, match="SAFETY"):
        GeminiProvider("k", post=blocked).complete(request())


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    if retry_after:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("http://x", code, "msg", headers, io.BytesIO(b"body text"))


def test_post_json_maps_429_to_rate_limit_with_retry_after():
    with mock.patch("urllib.request.urlopen", side_effect=_http_error(429, "12")):
        with pytest.raises(RateLimitError) as exc:
            post_json("http://x", {"Authorization": "Bearer SECRET"}, {})
    assert exc.value.retry_after == 12.0 and "SECRET" not in str(exc.value)


def test_post_json_maps_other_failures_to_provider_error():
    with mock.patch("urllib.request.urlopen", side_effect=_http_error(500)):
        with pytest.raises(ProviderError, match="500"):
            post_json("http://x", {}, {})
    with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("no route")):
        with pytest.raises(ProviderError, match="network error"):
            post_json("http://x", {}, {})


def test_make_provider_picks_class_and_never_echoes_secrets():
    assert make_provider("gemini", {"GEMINI_API_KEY": "k"}).name == "gemini"
    assert make_provider("openrouter", {"OPENROUTER_API_KEY": "k"}).name == "openrouter"
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        make_provider("gemini", {})
    with pytest.raises(ValueError, match="unknown provider"):
        make_provider("nope", {"X": "secret-value"})


def test_load_env_parses_without_overriding_existing(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n\nLLM_PROVIDER=gemini\nLLM_MODEL = "my-model"\nEMPTY=\nKEEP=from_file\n'
    )
    for k in ("LLM_PROVIDER", "LLM_MODEL", "EMPTY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KEEP", "from_shell")
    load_env(env_file)
    assert os.environ["LLM_PROVIDER"] == "gemini" and os.environ["LLM_MODEL"] == "my-model"
    assert os.environ["KEEP"] == "from_shell" and "EMPTY" not in os.environ
    monkeypatch.delenv("LLM_PROVIDER")
    monkeypatch.delenv("LLM_MODEL")
    load_env(tmp_path / "missing.env")  # a missing file is fine


@pytest.mark.parametrize("exc", [TimeoutError("read timed out"), ConnectionResetError("reset"),
                                 __import__("http.client").client.RemoteDisconnected("closed"),
                                 __import__("ssl").SSLError("UNEXPECTED_EOF")])
def test_network_failures_while_reading_become_provider_errors(monkeypatch, exc):
    import urllib.request

    from investigator.llm import providers

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            raise exc

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Resp())
    with pytest.raises(providers.ProviderError, match="network error"):
        providers.post_json("https://example.invalid", {}, {})


def test_gemini_json_mode_sets_the_response_mime_type_only_when_asked():
    from investigator.llm.providers import GeminiProvider
    from investigator.llm.types import LLMRequest, Message
    seen = []

    def post(url, headers, payload):
        seen.append(payload)
        return {"candidates": [{"content": {"parts": [{"text": "{}"}]}}], "usageMetadata": {}}

    req = LLMRequest(model="m", messages=[Message(role="user", content="hi")])
    GeminiProvider("k", post=post).complete(req)
    GeminiProvider("k", post=post, json_mode=True).complete(req)
    assert "responseMimeType" not in seen[0]["generationConfig"]
    assert seen[1]["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_malformed_empty_reply_is_returned_for_repair_not_raised():
    from investigator.llm.providers import GeminiProvider
    from investigator.llm.types import LLMRequest, Message

    def post(url, headers, payload):
        return {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}}],
                "usageMetadata": {"promptTokenCount": 7}}

    r = GeminiProvider("k", post=post).complete(LLMRequest(model="m", messages=[Message(role="user", content="x")]))
    assert r.text == "" and r.input_tokens == 7
