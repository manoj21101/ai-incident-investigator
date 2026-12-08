"""Traces in the shape of OpenTelemetry GenAI spans, stored as plain JSON (no collector needed).

Attribute names follow the OpenTelemetry semantic conventions for generative AI
(github.com/open-telemetry/semantic-conventions-genai). Those conventions are still marked
"Development" (December 2026), so the names we use are pinned in SEMCONV and anything that is
ours, not the spec's, lives under the "app." prefix. If the spec renames a field, only this
module changes.
"""
import itertools
import json
import uuid

from pydantic import BaseModel, Field

SEMCONV = "otel-genai-development-2026-12"


class Span(BaseModel):
    span_id: int
    parent_id: int | None
    name: str
    kind: str = "INTERNAL"
    start_s: float = 0.0
    duration_s: float = 0.0
    status: str = "OK"  # OK | ERROR
    attributes: dict = Field(default_factory=dict)


class Trace(BaseModel):
    trace_id: str
    semconv: str = SEMCONV
    spans: list[Span] = Field(default_factory=list)

    def to_json(self) -> str:
        return self.model_dump_json(indent=1)

    def by_operation(self, op: str) -> list[Span]:
        return [s for s in self.spans if s.attributes.get("gen_ai.operation.name") == op]


class Tracer:
    def __init__(self, trace_id: str | None = None):
        self.trace = Trace(trace_id=trace_id or uuid.uuid4().hex[:16])
        self._ids = itertools.count(1)
        self._clock = 0.0  # logical clock: sum of recorded durations, so traces are reproducible

    def span(self, name: str, parent: int | None, attributes: dict, kind: str = "INTERNAL",
             duration_s: float = 0.0, error: str | None = None) -> Span:
        s = Span(span_id=next(self._ids), parent_id=parent, name=name, kind=kind,
                 start_s=round(self._clock, 6), duration_s=round(duration_s, 6),
                 status="ERROR" if error else "OK",
                 attributes={**attributes, **({"error.type": error} if error else {})})
        self._clock += duration_s
        self.trace.spans.append(s)
        return s

    def close_root(self, root: Span) -> None:
        root.duration_s = round(self._clock - root.start_s, 6)


def compact(obj, limit: int = 2000) -> str:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."
