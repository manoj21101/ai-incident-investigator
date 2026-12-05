from collections.abc import Callable

from .types import LLMRequest, ProviderResponse


class FakeProvider:
    """Scripted provider for tests. Items are reply strings or exceptions to raise."""

    name = "fake"

    def __init__(self, responses: list[str | Exception] | Callable[[LLMRequest], str]):
        self._responses = responses
        self._queue = list(responses) if not callable(responses) else []
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> ProviderResponse:
        self.calls.append(request)
        if callable(self._responses):
            item = self._responses(request)
        else:
            if not self._queue:
                raise AssertionError("FakeProvider ran out of scripted responses")
            item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        input_tokens = sum(len(m.content) for m in request.messages) // 4 + 1
        return ProviderResponse(
            text=item, input_tokens=input_tokens, output_tokens=len(item) // 4 + 1
        )
