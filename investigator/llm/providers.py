import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable

from .types import LLMRequest, ProviderError, ProviderResponse, RateLimitError
import contextlib

PostFn = Callable[[str, dict, dict], dict]


def post_json(url: str, headers: dict, payload: dict, timeout: float = 60.0) -> dict:
    """POST JSON with the standard library (no extra dependency). Error messages never
    include request headers, so API keys cannot leak into logs or the cache."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:300]
        if e.code == 429:
            retry_after = None
            raw = e.headers.get("Retry-After") if e.headers else None
            if raw:
                with contextlib.suppress(ValueError):
                    retry_after = float(raw)
            raise RateLimitError(f"HTTP 429: {body}", retry_after=retry_after) from None
        raise ProviderError(f"HTTP {e.code}: {body}") from None
    except urllib.error.URLError as e:
        raise ProviderError(f"network error: {e.reason}") from None
    except (TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
        # errors raised while reading the body (timeouts, resets, TLS EOF) used to escape and
        # crash the run instead of aborting it cleanly; they are infrastructure, not answers
        raise ProviderError(f"network error: {type(e).__name__}: {e}") from None
    except json.JSONDecodeError as e:
        raise ProviderError(f"provider returned invalid JSON: {e}") from None


def _estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, api_key: str, post: PostFn = post_json,
                 base_url: str = "https://openrouter.ai/api/v1"):
        self._key, self._post, self._base = api_key, post, base_url

    def complete(self, request: LLMRequest) -> ProviderResponse:
        payload = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        data = self._post(f"{self._base}/chat/completions",
                          {"Authorization": f"Bearer {self._key}"}, payload)
        if "error" in data:  # OpenRouter can return errors inside an HTTP 200 body
            err = data["error"] if isinstance(data["error"], dict) else {"message": data["error"]}
            message = str(err.get("message", err))[:300]
            if err.get("code") == 429:
                raise RateLimitError(f"rate limited: {message}")
            raise ProviderError(f"provider error: {message}")
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError(f"unexpected response shape: {str(data)[:200]}") from None
        if not text:
            raise ProviderError("empty reply from model")
        usage = data.get("usage") or {}
        prompt_text = "".join(m.content for m in request.messages)
        return ProviderResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or _estimate_tokens(prompt_text)),
            output_tokens=int(usage.get("completion_tokens") or _estimate_tokens(text)),
        )


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, post: PostFn = post_json,
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 json_mode: bool = False):
        self._key, self._post, self._base = api_key, post, base_url
        # JSON mode asks the API for a JSON body. The agent needs it: its prompt describes tools,
        # and without it Gemini sometimes tries a native function call and returns
        # MALFORMED_FUNCTION_CALL with no text. It is a provider setting, not part of the
        # request, so it does not change cache keys or invalidate existing recordings.
        self.json_mode = json_mode

    def complete(self, request: LLMRequest) -> ProviderResponse:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in request.messages if m.role != "system"
        ]
        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
                **({"responseMimeType": "application/json"} if self.json_mode else {}),
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        data = self._post(f"{self._base}/models/{request.model}:generateContent",
                          {"x-goog-api-key": self._key}, payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(f"no candidates returned: {str(data.get('promptFeedback', data))[:200]}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
        finish = str(candidates[0].get("finishReason") or "")
        if not text and finish.startswith("MALFORMED"):
            # The model produced unusable output (e.g. a botched native function call). That is a
            # model answer, not an outage: return it empty so the client's repair step asks for a
            # valid reply, instead of aborting the whole run.
            text = ""
            return ProviderResponse(text=text, input_tokens=int((data.get("usageMetadata") or {})
                                                                .get("promptTokenCount") or 1),
                                    output_tokens=0)
        if not text:
            # thinking models can spend the whole token budget before answering
            raise ProviderError(f"empty reply (finishReason={candidates[0].get('finishReason')}); "
                                "try a larger max_tokens")
        usage = data.get("usageMetadata") or {}
        prompt_text = "".join(m.content for m in request.messages)
        return ProviderResponse(
            text=text,
            input_tokens=int(usage.get("promptTokenCount") or _estimate_tokens(prompt_text)),
            output_tokens=int((usage.get("candidatesTokenCount") or 0)
                              + (usage.get("thoughtsTokenCount") or 0)) or _estimate_tokens(text),
        )


def make_provider(name: str, env: dict | None = None):
    env = os.environ if env is None else env
    keys = {"openrouter": ("OPENROUTER_API_KEY", OpenRouterProvider),
            "gemini": ("GEMINI_API_KEY", GeminiProvider)}
    if name not in keys:
        raise ValueError(f"unknown provider '{name}'; choose from {sorted(keys)}")
    var, cls = keys[name]
    key = env.get(var)
    if not key:
        raise ValueError(f"{var} is not set (put it in .env, never in code)")
    return cls(key)
