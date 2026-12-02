import time
from pathlib import Path
from typing import Callable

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


def load_scenarios(directory: str | Path) -> list[Scenario]:
    paths = sorted(Path(directory).glob("inc-*.json"))
    if not paths:
        raise ValueError(f"no scenario files (inc-*.json) found in {directory}")
    scenarios = [Scenario.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]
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
