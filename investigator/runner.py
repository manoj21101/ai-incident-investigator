import time
from pathlib import Path
from collections.abc import Callable

from benchmark.schemas import Scenario

from .base import Investigator
from .llm.cache import CacheMiss
from .llm.client import CallBudgetExceeded
from .llm.types import ProviderError
from .scoring import RunOutcome, score_run


class BenchmarkAborted(RuntimeError):
    """An infrastructure problem (rate limit, outage, budget, missing recording) stopped the
    run. These are never scored as wrong answers."""

    def __init__(self, cause: Exception, completed: list[RunOutcome], total: int):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause, self.completed, self.total = cause, completed, total


def scenario_problems(scenarios: list[Scenario]) -> list[str]:
    """ADR 004: a fault must cross the detectable-regression threshold, a control must not."""
    return [
        f"{s.scenario_id} is labelled is_incident={s.label.is_incident} "
        f"but crosses_threshold={s.label.crosses_threshold}"
        for s in scenarios
        if s.label.is_incident != s.label.crosses_threshold
    ]


def load_scenarios(directory: str | Path, strict: bool = True,
                   split: str | None = None) -> list[Scenario]:
    paths = sorted(Path(directory).glob("inc-*.json"))
    if not paths:
        raise ValueError(f"no scenario files (inc-*.json) found in {directory}")
    scenarios = [Scenario.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]
    if strict:
        problems = scenario_problems(scenarios)
        if problems:
            raise ValueError(
                "scenarios violate ADR 004 (a fault must cross the threshold, a control must "
                "not), so their labels cannot be trusted: " + "; ".join(problems)
                + ". Regenerate with: uv run python -m benchmark.generate"
            )
    if split is not None:
        scenarios = [s for s in scenarios if s.split == split]
        if not scenarios:
            raise ValueError(f"no scenarios in split '{split}' under {directory}")
    return sorted(scenarios, key=lambda s: s.scenario_id)


def run_benchmark(
    investigator: Investigator,
    scenarios: list[Scenario],
    repeats: int,
    pause_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[int, int, RunOutcome], None] | None = None,
) -> list[RunOutcome]:
    """Repeat-outer, scenario-inner: if quota runs out, earlier repeats are still complete."""
    outcomes: list[RunOutcome] = []
    total = len(scenarios) * repeats
    for run_index in range(repeats):
        for scenario in scenarios:
            try:
                # the investigator only ever sees the evidence, never the label
                result = investigator.investigate(scenario.investigator_view(), run_index=run_index)
            except (ProviderError, CallBudgetExceeded, CacheMiss) as e:
                raise BenchmarkAborted(e, outcomes, total) from e
            outcome = score_run(scenario, result, run_index)
            outcomes.append(outcome)
            if progress:
                progress(len(outcomes), total, outcome)
            if pause_s and outcome.live_calls:
                sleep(pause_s)  # pace live calls to respect per-minute limits
    return outcomes
