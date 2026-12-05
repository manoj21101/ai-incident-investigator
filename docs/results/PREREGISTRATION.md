# Pre-registration: the held-out test split

Status: DRAFT until the owner signs it at the bottom and commits it under the tag `prereg-v1`.
Written 2026-12-05, before L1 (deterministic evidence tools) exists, and before any
investigator or baseline has been run on the enlarged test split.

The point of this file is to fix, in advance, what will be measured, how, and what result
would count as L1 failing, so the test numbers cannot be chosen after they are seen.

## 1. The frozen test set

test_scenarios_sha256: e64d0a16761220b8e59741aa66b7a008fc2d6192a71bf840b21f4ca54f22d999

- 72 scenarios = 36 incidents x 2 evidence levels (full, metrics_only).
- Produced by `uv run python -m benchmark.generate` on the pinned stack (MiniLM, torch 2.2.2,
  Intel Mac). Check with `uv run python -m benchmark.freeze`.
- `investigator.bench --split test` (and `--split all`) refuses to run unless the working tree is
  clean, HEAD is at a tag, and the test scenarios hash to the value above. The tag, commit and
  hash are written into the report.

| family (fault_type) | truth label | test incidents | seen in dev? |
|---|---|---|---|
| retrieval_depth | retrieval_depth | 6 | yes |
| missing_document | missing_document | 6 | yes |
| embedding_mismatch | embedding_mismatch | 6 | yes |
| controls (no_fault, harmless_change) | no_incident | 6 | yes |
| embedding_drift | embedding_mismatch | 6 | **no** |
| stale_corpus | stale_index | 6 | **no** |

The two unseen families use mechanisms that never appear in dev, but their causes are already in
the closed label list, so the l0-v1 prompt is unchanged.
- embedding_drift: queries are embedded by a different revision of the same model (simulated as
  a blend, weight 0.75 to 0.9, of the healthy space and an unrelated one). The degradation is
  partial, unlike the dev mismatches.
- stale_corpus: the index was built from an older snapshot in which 4 to 6 documents were early
  drafts (heading only). No document is missing and no config hash changes.

The dev split (34 scenarios, 17 incidents) is unchanged byte for byte; a test pins its ids.

## 2. What will be compared

All runs: gemini-3.5-flash-lite, temperature 0, 1 repeat, prompts frozen at the run tag.

| investigator | role |
|---|---|
| majority | floor: constant answer fitted on dev labels |
| threshold_rule | floor: ADR 004 detection plus the commonest dev incident cause |
| rules_only | step 3: a frozen deterministic classifier over the L1 features, no LLM |
| l0-v1 | the current prompt |
| l0-v2 | the prompt fix (always rank hypotheses, even when abstaining) |
| l0-v2+L1 | l0-v2 plus L1 measurements in the evidence |

Each investigator is run on the test split **once**. If a run aborts (rate limit, outage), it is
resumed from the cache; that is not a new sample.

## 3. Primary measure and hypotheses

Primary measure: incident attribution accuracy at the metrics_only level, over the 30 test
incidents (controls excluded). A run counts as correct only if the verdict equals the truth
label; abstentions and wrong labels are both not correct and are reported separately.

Test: exact McNemar (one-sided binomial on the discordant incidents), paired by incident,
alpha 0.05. No correction is applied to H1; H2 and H3 are reported with their p-values.

- **H1 (L1 helps):** l0-v2+L1 attributes more test incidents correctly than l0-v2 at metrics_only.
- **H2 (beats the floor):** l0-v2+L1 beats threshold_rule at metrics_only.
- **H3 (the LLM earns its place):** l0-v2+L1 beats rules_only at metrics_only.

Power, stated honestly: with exact McNemar, 5 discordant incidents all in one direction give
p = 0.031; 7 of 8 give p = 0.035. An improvement of only 2 to 3 incidents out of 30 will
not be significant, and will be reported as "not shown", not as "no effect".

## 4. What counts as L1 failing

L1 is declared to have **failed** if any of these holds on test:
1. H1 is not supported (p >= 0.05).
2. At full evidence, l0-v2+L1 gets 2 or more fewer incidents right than l0-v2 (L1 must not
   distract the model when the configs are visible).
3. l0-v2+L1 raises more than 1 false alarm across the 12 control runs (6 controls x 2 levels).

Separately, if rules_only scores at least as high as l0-v2+L1 at metrics_only, the write-up
will say that the measurements, not the LLM, carry the result.

## 5. Secondary results (reported, no pass/fail)

- Accuracy at the full level; controls; per family; correct / abstained / wrong.
- The two unseen families on their own (12 incidents). Expectation, written in advance: the
  threshold_rule and majority baselines score 0 on stale_corpus by construction, and any
  investigator that was tuned only on dev patterns may fail on both families.
- l0-v1 versus l0-v2, to measure the prompt fix alone.
- Live calls and tokens per run.

## 6. Known weaknesses of this test set

- All 6 stale_corpus incidents sit just past the threshold (recall -0.107, three questions).
  They test detection at the margin as much as attribution.
- embedding_drift at full evidence shows a different revision string for the query embedder,
  so at full it is close to readable; metrics_only is the real test.
- 36 incidents from one 14-document corpus and 28 questions; faults are injected, not natural.
- The two levels of one incident are paired, not independent, so the test is paired.

## 7. Rules after registration

- No change to prompts, L1 features, rules_only or the generator after any test number is seen.
  A bug found during the test run is fixed, reported, and the whole test run is repeated under a
  new tag, with both results published.
- All results are published, including a failed L1.

## Sign-off

Owner: ______  Date: ______  Registered under tag: prereg-v1  Test run tag: ______
