from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import argparse
import os
import re
from datetime import datetime, UTC
from pathlib import Path

from benchmark import freeze

from .baselines import run_baselines
from .l0 import VERSIONS, L0Investigator
from .llm.cache import CacheMode, DiskCache
from .llm.client import LLMClient
from .llm.env import load_env
from .llm.providers import make_provider
from .runner import BenchmarkAborted, load_scenarios, run_benchmark
from .scoring import BenchmarkReport, RunMeta, RunOutcome, format_report, summarize

KEY_VARS = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the L0 investigator on the benchmark")
    parser.add_argument("--scenarios", default="benchmark/scenarios")
    parser.add_argument("--investigator", choices=VERSIONS, default="l0-v1",
                        help="prompt version: l0-v1 (original), l0-v2 (prompt fix), "
                             "l0-v2-l1 (prompt fix plus L1 measurements), "
                             "l0-v3 (l0-v2 plus an explicit abstention rule)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-live-calls", type=int, default=20,
                        help="hard cap on provider requests, including failed attempts")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev",
                        help="dev is for tuning; use test sparingly, and never tune on it")
    parser.add_argument("--pause", type=float, default=5.0,
                        help="seconds to wait after each live run (per-minute limits)")
    parser.add_argument("--mode", choices=[m.value for m in CacheMode], default="read_write")
    parser.add_argument("--cache", default=".cache/llm")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out", default=None)
    parser.add_argument("--prereg", default=str(freeze.PREREG_PATH),
                        help="pre-registration file holding the frozen test-split hash")
    args = parser.parse_args(argv)

    load_env()
    provider_name, model = os.environ.get("LLM_PROVIDER"), os.environ.get("LLM_MODEL")
    if not provider_name or not model:
        print("Set LLM_PROVIDER and LLM_MODEL in .env first.")
        return 2
    mode = CacheMode(args.mode)
    env = dict(os.environ)
    var = KEY_VARS.get(provider_name)
    if mode == CacheMode.REPLAY and var and not env.get(var):
        env[var] = "replay-only"  # replay never calls the provider, so no key is needed
    try:
        provider = make_provider(provider_name, env)
        scenarios = load_scenarios(args.scenarios, split=None if args.split == "all" else args.split)
    except (ValueError, FileNotFoundError) as e:
        print(f"setup problem: {e}")
        return 2

    provenance: dict = {}
    if args.split != "dev":
        # the test split is measured once, on tagged code, on exactly the pre-registered scenarios
        problems, provenance = freeze.frozen_run_problems(args.scenarios, args.prereg)
        if problems:
            print(f"REFUSED: --split {args.split} includes the frozen test split.")
            for p in problems:
                print(f"  - {p}")
            return 2

    client = LLMClient(provider, DiskCache(args.cache), mode=mode, max_live_calls=args.max_live_calls)
    investigator = L0Investigator(client, model, max_tokens=args.max_tokens,
                                  version=args.investigator)
    total = len(scenarios) * args.repeats
    if args.split != "dev":
        print(f"NOTE: running the {args.split} split. Do not tune prompts on it, or it stops "
              "being an honest held-out measurement.\n")
    print(f"{investigator.name} on {len(scenarios)} scenarios x {args.repeats} repeats = {total} runs | "
          f"{provider_name}/{model} | mode {mode.value} | live-call budget {args.max_live_calls} | "
          f"pause {args.pause}s\n")

    def progress(done: int, total: int, o: RunOutcome) -> None:
        source = "live" if o.live_calls else "cached"
        print(f"[{done}/{total}] {o.scenario_id} repeat {o.run_index}: "
              f"{o.verdict or 'FORMAT FAILURE'} -> {o.status} ({source})")

    try:
        outcomes = run_benchmark(investigator, scenarios, args.repeats,
                                 pause_s=args.pause, progress=progress)
    except BenchmarkAborted as e:
        print(f"\nABORTED after {len(e.completed)} of {e.total} runs: {e}")
        print("Completed calls are cached. Fix the cause and re-run the same command to resume.")
        print("No report was written, because partial results would mislead.")
        return 3

    meta = RunMeta(investigator=investigator.name, provider=provider_name, model=model,
                   namespace=investigator.namespace, repeats=args.repeats, split=args.split,
                   scenario_ids=[s.scenario_id for s in scenarios],
                   created_at=datetime.now(UTC).isoformat(timespec="seconds"),
                   **provenance)
    # baselines are fitted on dev labels only, even when this run is on test
    try:
        dev = load_scenarios(args.scenarios, split="dev")
        baselines = run_baselines(scenarios, fit_on=dev)
    except ValueError as e:
        print(f"baselines skipped: {e}")
        baselines = {}
    report = BenchmarkReport(meta=meta, summary=summarize(outcomes), outcomes=outcomes,
                             baselines=baselines)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    out = Path(args.out) if args.out else Path("runs") / f"{investigator.name}-{slug}-{investigator.namespace}-{args.split}-r{args.repeats}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print("\n" + format_report(report))
    print(f"\nreport written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
