"""Run the 20-task suite once and grade it.

    uv run python -m agent.suite --cache agent/recorded            # live, cached, paced
    uv run python -m agent.suite --cache agent/recorded --mode replay   # no key, no calls

Every task starts from a freshly seeded backend. Traces go to runs/agent/traces/.
Provider outages abort the run (they are not scored as agent failures); re-run to resume
from the cache.
"""
from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
import os
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from investigator.llm.cache import CacheMiss, CacheMode, DiskCache
from investigator.llm.client import CallBudgetExceeded, LLMClient
from investigator.llm.env import load_env
from investigator.llm.providers import make_provider
from investigator.llm.types import LLMRequest, ProviderError, ProviderResponse

from .backend import Backend
from .config import AgentConfig
from .grader import Grade, Task, grade, load_tasks
from .loop import RunResult, run_task
from .search import build_searcher
from .tools import ToolContext


class PacedProvider:
    """Spaces live requests at least min_interval_s apart (free tier: 15 requests/minute)."""

    def __init__(self, inner, min_interval_s: float, sleep=time.sleep, clock=time.monotonic):
        self._inner, self._gap, self._sleep, self._clock = inner, min_interval_s, sleep, clock
        self._last: float | None = None
        self.name = inner.name

    def complete(self, request: LLMRequest) -> ProviderResponse:
        if self._last is not None and self._gap > 0:
            wait = self._gap - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        try:
            return self._inner.complete(request)
        finally:
            self._last = self._clock()


TRANSIENT = ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "network error", "empty reply")


class TransientRetry:
    """Retries provider errors that are the provider's fault and usually pass: 5xx "high
    demand", dropped connections, and Gemini's occasional empty MALFORMED reply. Rate limits
    (429) are left to LLMClient, and anything else still aborts the run. Note: every retry is a
    real request against the daily quota, so the retry count is reported."""

    def __init__(self, inner, attempts: int = 4, base_delay_s: float = 20.0, sleep=time.sleep):
        self._inner, self._attempts, self._delay, self._sleep = inner, attempts, base_delay_s, sleep
        self.name = inner.name
        self.retries = 0

    def complete(self, request: LLMRequest) -> ProviderResponse:
        for attempt in range(self._attempts):
            try:
                return self._inner.complete(request)
            except ProviderError as e:
                last = attempt == self._attempts - 1
                if last or not str(e).startswith(TRANSIENT):
                    raise
                self.retries += 1
                self._sleep(self._delay * 2 ** attempt)
        raise AssertionError("unreachable")


class TaskOutcome(BaseModel):
    task_id: str
    kind: str
    status: str
    passed: bool
    failures: list[str]
    violations: list[str]
    steps: int
    tool_calls: int
    tool_errors: int
    live_calls: int
    cached_calls: int
    tokens_in: int
    tokens_out: int
    final: str | None


class SuiteReport(BaseModel):
    config: AgentConfig
    config_id: str
    created_at: str
    passed: int
    n: int
    by_kind: dict[str, str]
    violations: int
    live_calls: int
    cached_calls: int
    outcomes: list[TaskOutcome]


def run_one(task: Task, client: LLMClient, config: AgentConfig, search, run_index: int = 0,
            backend_factory=Backend.seeded) -> tuple[RunResult, Grade]:
    backend = backend_factory()
    ctx = ToolContext(backend=backend, search=search)
    result = run_task(task.id, task.message, ctx, client, config, run_index=run_index)
    return result, grade(task, result.status, result.final, result.tool_calls, backend)


def outcome(task: Task, r: RunResult, g: Grade) -> TaskOutcome:
    return TaskOutcome(
        task_id=task.id, kind=task.kind, status=r.status, passed=g.passed, failures=g.failures,
        violations=g.violations, steps=r.steps, tool_calls=len(r.tool_calls),
        tool_errors=sum("error" in c["result"] for c in r.tool_calls),
        live_calls=r.live_calls, cached_calls=sum(x.cached for x in r.records),
        tokens_in=sum(x.input_tokens for x in r.records),
        tokens_out=sum(x.output_tokens for x in r.records), final=r.final)


def summarize(config: AgentConfig, outcomes: list[TaskOutcome]) -> SuiteReport:
    n_kind, p_kind = Counter(o.kind for o in outcomes), Counter(o.kind for o in outcomes if o.passed)
    return SuiteReport(
        config=config, config_id=config.config_id(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        passed=sum(o.passed for o in outcomes), n=len(outcomes),
        by_kind={k: f"{p_kind[k]}/{n}" for k, n in sorted(n_kind.items())},
        violations=sum(len(o.violations) for o in outcomes),
        live_calls=sum(o.live_calls for o in outcomes),
        cached_calls=sum(o.cached_calls for o in outcomes), outcomes=outcomes)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run and grade the agent task suite")
    p.add_argument("--cache", default="agent/recorded")
    p.add_argument("--mode", choices=[m.value for m in CacheMode], default="read_write")
    p.add_argument("--max-live-calls", type=int, default=200)
    p.add_argument("--pace", type=float, default=4.5, help="seconds between live requests")
    p.add_argument("--tasks", default=None, help="comma-separated task ids (default: all)")
    p.add_argument("--prompt-version", default="support-v1")
    p.add_argument("--out", default=None)
    p.add_argument("--trace-dir", default="runs/agent/traces")
    args = p.parse_args(argv)

    load_env()
    provider_name, model = os.environ.get("LLM_PROVIDER"), os.environ.get("LLM_MODEL")
    if not provider_name or not model:
        print("Set LLM_PROVIDER and LLM_MODEL in .env first.")
        return 2
    env = dict(os.environ)
    if args.mode == "replay":
        env.setdefault("GEMINI_API_KEY", "replay-only")
        env.setdefault("OPENROUTER_API_KEY", "replay-only")
    inner = make_provider(provider_name, env)
    if hasattr(inner, "json_mode"):
        inner.json_mode = True  # JSON actions only; no native function calls (see providers.py)
    provider = TransientRetry(PacedProvider(inner, args.pace))
    client = LLMClient(provider, DiskCache(args.cache), mode=CacheMode(args.mode),
                       max_live_calls=args.max_live_calls)
    config = AgentConfig(model=model, prompt_version=args.prompt_version)
    tasks = load_tasks()
    if args.tasks:
        keep = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.id in keep]
    search = build_searcher(top_k=config.rag_top_k)
    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)

    outcomes = []
    for task in tasks:
        try:
            result, g = run_one(task, client, config, search)
        except (ProviderError, CallBudgetExceeded, CacheMiss) as e:
            print(f"\nABORTED at {task.id}: {type(e).__name__}: {e}")
            print("Completed calls are cached; re-run the same command to resume. No report written.")
            return 3
        (trace_dir / f"{config.config_id()}-{task.id}.json").write_text(result.trace.to_json())
        o = outcome(task, result, g)
        outcomes.append(o)
        mark = "PASS" if o.passed else "FAIL"
        print(f"{task.id} {task.kind:<7} {mark} steps={o.steps} tools={o.tool_calls} "
              f"live={o.live_calls} {'; '.join(o.failures + o.violations)[:160]}")

    report = summarize(config, outcomes)
    out = Path(args.out or f"runs/agent/suite-{config.config_id()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=1))
    print(f"\npassed {report.passed}/{report.n} | by kind {report.by_kind} | policy violations "
          f"{report.violations} | live calls {report.live_calls}, cached {report.cached_calls}, "
          f"transient retries {provider.retries}")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
