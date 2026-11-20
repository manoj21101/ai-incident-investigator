# 004: What counts as an incident

## Context
The investigator needs a measurable definition of "the app got worse". The
eval set has 28 questions, so one question is worth 0.036 recall. The system is
deterministic (exact FAISS index, pinned embedder), so there is no run-to-run
noise; the question is what size of change is meaningful.

## Decision
- A run shows a **detectable regression** if recall@k drops by >= 0.10
  (about 3 questions) or MRR drops by >= 0.10 versus the healthy baseline.
  Increases are never regressions.
- Ground truth for a benchmark scenario is assigned by the fault injector, not
  derived from this threshold.
- Every injected fault scenario must cross the threshold, otherwise it is
  redesigned (e.g. remove two documents instead of one).
- Controls: `no_fault` (nothing changed) and `red_herring` (a config change
  that does not degrade the app, e.g. chunk_size=128) must be diagnosed as
  "no incident".

## Why 0.10
In the sweeps, chunk_size=128 lost 2 questions (recall -0.071) while MRR rose
(+0.104). A 2-question change is within what an equivalent config can produce,
so it should not be called a failure. 3 questions is the smallest change I
would call meaningful on this eval set.

## Limits
The threshold is a judgement call tied to a small eval set. With a larger
set, use a proportion or a bootstrap confidence interval instead.