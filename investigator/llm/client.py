import json
import re
import time
from typing import TypeVar
from collections.abc import Callable

from pydantic import BaseModel

from .cache import CacheEntry, CacheMiss, CacheMode, DiskCache, cache_key
from .types import CallRecord, LLMRequest, Message, Provider, ProviderResponse, RateLimitError

T = TypeVar("T", bound=BaseModel)


class CallBudgetExceeded(RuntimeError):
    pass


class StructuredOutputError(RuntimeError):
    def __init__(self, message: str, records: list[CallRecord]):
        super().__init__(message)
        self.records = records  # tokens spent on failed attempts still count


def extract_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in reply")
    return json.loads(cleaned[start : end + 1])


class LLMClient:
    def __init__(
        self,
        provider: Provider,
        cache: DiskCache | None = None,
        mode: CacheMode = CacheMode.READ_WRITE,
        max_live_calls: int | None = None,
        pricing: dict[str, tuple[float, float]] | None = None,  # model -> $ per 1M (in, out)
        max_rate_limit_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._provider = provider
        self._cache = cache
        self._mode = mode
        self._max_live_calls = max_live_calls
        self._pricing = pricing or {}
        self._max_rl_retries = max_rate_limit_retries
        self._sleep = sleep
        self.live_calls = 0  # provider requests made, including rate-limited attempts

    def _cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price_in, price_out = self._pricing.get(model, (0.0, 0.0))
        return (input_tokens * price_in + output_tokens * price_out) / 1_000_000

    def _record(
        self, request: LLMRequest, response: ProviderResponse, cached: bool, latency_s: float
    ) -> CallRecord:
        return CallRecord(
            provider=self._provider.name,
            model=request.model,
            cached=cached,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_s=latency_s,
            est_cost_usd=self._cost(request.model, response.input_tokens, response.output_tokens),
        )

    def _call_live(self, request: LLMRequest) -> ProviderResponse:
        attempt = 0
        last_error: RateLimitError | None = None
        while True:
            if self._max_live_calls is not None and self.live_calls >= self._max_live_calls:
                detail = f" (last provider error: {last_error})" if last_error else ""
                raise CallBudgetExceeded(
                    f"live call budget of {self._max_live_calls} reached{detail}"
                ) from last_error
            self.live_calls += 1
            try:
                return self._provider.complete(request)
            except RateLimitError as e:
                last_error = e
                if attempt >= self._max_rl_retries:
                    raise
                delay = e.retry_after if e.retry_after is not None else min(2**attempt, 30)
                self._sleep(delay)
                attempt += 1

    def complete(
        self, request: LLMRequest, run_index: int = 0, namespace: str = ""
    ) -> tuple[ProviderResponse, CallRecord]:
        key = cache_key(self._provider.name, request, run_index, namespace)
        if self._cache is not None and self._mode != CacheMode.RECORD:
            entry = self._cache.get(key)
            if entry is not None:
                return entry.response, self._record(request, entry.response, True, 0.0)
            if self._mode == CacheMode.REPLAY:
                raise CacheMiss(f"no recorded response for {self._provider.name}/{request.model} "
                                f"run_index={run_index} namespace={namespace!r}")

        start = time.perf_counter()
        response = self._call_live(request)
        latency = time.perf_counter() - start
        if self._cache is not None:
            self._cache.put(
                CacheEntry(key=key, provider=self._provider.name, run_index=run_index,
                           namespace=namespace, request=request, response=response,
                           latency_s=latency)
            )
        return response, self._record(request, response, False, latency)

    def complete_structured(
        self,
        request: LLMRequest,
        schema: type[T],
        run_index: int = 0,
        namespace: str = "",
        max_repairs: int = 2,
    ) -> tuple[T, list[CallRecord]]:
        messages = list(request.messages)
        records: list[CallRecord] = []
        last_error, last_reply = "", ""
        for _ in range(max_repairs + 1):
            attempt_request = request.model_copy(update={"messages": messages})
            response, record = self.complete(attempt_request, run_index, namespace)
            records.append(record)
            try:
                return schema.model_validate(extract_json(response.text)), records
            except ValueError as e:  # JSON errors and pydantic ValidationError both land here
                last_error, last_reply = str(e)[:500], response.text[:300]
                messages = messages + [
                    Message(role="assistant", content=response.text),
                    Message(
                        role="user",
                        content=f"Your reply was not valid for the required JSON schema: "
                        f"{last_error}\nReply with ONLY the corrected JSON object.",
                    ),
                ]
        raise StructuredOutputError(
            f"no valid structured output after {max_repairs + 1} attempts: {last_error} "
            f"| last reply: {last_reply!r}",
            records,
        )
