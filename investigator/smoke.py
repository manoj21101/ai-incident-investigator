import os
import sys

from pydantic import BaseModel

from .llm.cache import DiskCache
from .llm.client import CallBudgetExceeded, LLMClient, StructuredOutputError
from .llm.env import load_env
from .llm.providers import make_provider
from .llm.types import LLMRequest, Message, ProviderError


class Ping(BaseModel):
    status: str
    answer: int


def main() -> int:
    load_env()
    name, model = os.environ.get("LLM_PROVIDER"), os.environ.get("LLM_MODEL")
    if not name or not model:
        print("Set LLM_PROVIDER (openrouter|gemini) and LLM_MODEL in .env first.")
        return 2
    try:
        provider = make_provider(name)
    except ValueError as e:
        print(f"setup problem: {e}")
        return 2

    client = LLMClient(provider, DiskCache(".cache/llm"), max_live_calls=3, max_rate_limit_retries=0)
    request = LLMRequest(
        model=model,
        messages=[
            Message(role="system", content="You reply with a single JSON object and nothing else."),
            Message(role="user", content='Reply with {"status": "ok", "answer": N} where N is 7 times 6.'),
        ],
        temperature=0.0,
        max_tokens=1024,
    )
    try:
        for attempt in (1, 2):  # the second call must be served from the cache
            ping, records = client.complete_structured(request, Ping, namespace="smoke")
            for r in records:
                print(f"call {attempt}: cached={r.cached} in={r.input_tokens} "
                      f"out={r.output_tokens} latency={r.latency_s:.2f}s")
            print(f"  parsed: {ping}")
    except (ProviderError, StructuredOutputError, CallBudgetExceeded) as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return 1
    print(f"\nlive provider requests used: {client.live_calls} (expected 1: second call was cached)")
    return 0 if ping.answer == 42 and client.live_calls == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
