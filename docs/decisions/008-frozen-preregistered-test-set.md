# 008: The test set is frozen, pre-registered and run once

- Status: Accepted (2026-12-05)

## Context
L1 was designed after reading L0's dev failures. Measuring it on dev would overstate it, and
any change made after seeing test numbers would make the test set worthless.

## Decision
- A SHA-256 hash of every test scenario file, the planned comparisons and the failure criteria
  are written in docs/results/PREREGISTRATION.md and tagged (`prereg-v1`) before the method
  under test exists.
- `investigator.bench --split test` (and `all`) refuses to run unless the working tree is clean,
  HEAD is at a tag, and the test files match the registered hash. Reports record tag, commit
  and hash.
- Each investigator runs on test once. Infrastructure aborts resume from the cache; they are not
  new samples.
- The analysis is the registered one (`investigator/prereg.py`), and every result is published,
  including failures.
- Once used, a test set is spent: new claims need a new, freshly registered test set.

## Why
It turned "L1 might help" into a claim that could fail, and it did (H1 not supported). It also
caught a dev improvement (the l0-v2 prompt fix) that did not hold on test.

## Limits
The hash covers bytes written on one machine and stack (Intel Mac, torch 2.2.2); regenerating
elsewhere may change floats and therefore the hash, so the committed files are the frozen set.
