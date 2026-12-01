from typing import Literal, Protocol

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float = 0.0
    max_tokens: int = 1024


class ProviderResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int


class CallRecord(BaseModel):
    """One model call (or one cache hit). Cache hits keep the original token counts
    so list-price cost can be reported, but are marked cached so live spend stays honest."""

    provider: str
    model: str
    cached: bool
    input_tokens: int
    output_tokens: int
    latency_s: float
    est_cost_usd: float


class ProviderError(Exception):
    pass


class RateLimitError(ProviderError):
    def __init__(self, message: str = "rate limited", retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class Provider(Protocol):
    name: str

    def complete(self, request: LLMRequest) -> ProviderResponse: ...
