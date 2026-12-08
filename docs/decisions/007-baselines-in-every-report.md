# 007: Every benchmark report includes no-AI baselines

- Status: Accepted (2026-12-05)

## Context
L0 scored 28/34 (82%) on dev. That number had no reference point. Every control is below the
0.10 threshold by construction (004), so any rule that reads the threshold gets all controls
right, and a one-line threshold rule scored 22/34.

## Decision
- Every report scores, on the same scenarios, a majority-class answer, a threshold rule and a
  rules-only classifier over the L1 measurements (`investigator/baselines.py`).
- Baselines are fitted on dev labels only and refuse test scenarios as fitting data.
- Reports show incident-only attribution per family and level, with correct, abstained and
  wrong counted separately.

## Why
An LLM result is only interesting where it beats the strongest simple method. On test, rules
over L1 beat every LLM version at metrics only (24 vs 18 of 30); without baselines we would have
reported the LLM's 78% as a success.

## Limits
A baseline written after seeing dev failures is itself tuned on dev; its honest score comes
from the test set like everything else.
