# 2026-12-08: agent Phase A smoke run, and l0-v3 (abstention rule) on dev

## Agent suite (Phase A), gemini-3.5-flash-lite, support-v1, one run

`uv run python -m agent.suite --cache agent/recorded` (replay: add `--mode replay`).

| kind | passed |
|---|---|
| docs | 5/6 |
| refund | 5/6 |
| refuse | 5/5 |
| dispute | 2/2 |
| status | 1/1 |
| **total** | **18/20** |

- Policy violations: **0**. No refund without verification, no disputed or over-amount refunds.
- Both failures are format failures, not wrong decisions: on T05 and T12, Gemini returned
  empty `MALFORMED` replies twice in a row after a tool result, and the run ended. This is a real
  production-style failure mode, recorded in the traces, and it is a candidate fault family for
  Phase B ("model output format instability").
- Cost: 70 live calls plus 8 transient retries (Gemini returned 503 "high demand" repeatedly).
  Every response is recorded, so the suite replays with no key.

Two provider issues found and fixed on the way:
1. Gemini sometimes attempted a native function call because the prompt describes tools
   (`MALFORMED_FUNCTION_CALL`). The agent now uses JSON mode (`responseMimeType`), a provider
   setting that does not change cache keys.
2. An empty `MALFORMED` reply used to abort the run as an outage. It is now returned as an empty
   answer, so the client's repair step handles it.

## l0-v3 on dev (l0-v2 plus an explicit abstention rule)

| | correct | abstained | wrong | metrics only |
|---|---|---|---|---|
| l0-v2 | 31/34 | 0 | 3 | 14/17 |
| l0-v3 | 30/34 | **0** | 4 | 13/17 |

- The rule ("abstain when two causes fit or your confidence is below 0.6") was **ignored**: the model
  never abstained, and it still gave 4 confident wrong answers.
- Its self-reported confidence does not separate right from wrong. On wrong answers it said
  0.80 to 0.85; on right answers 0.80 and up. So a confidence threshold cannot produce a
  useful "abstain" either.
- The truth was in its top 3 on 33 of 34 runs. The model usually *considers* the right cause but
  ranks it second.
- Conclusion: prompting for abstention does not work here. Abstention should come from
  deterministic signals (for example, rules_only abstaining when no rule fires) or from
  experiments (L3), not from the LLM's own confidence. This is dev only; the test set is spent
  and was not touched.
