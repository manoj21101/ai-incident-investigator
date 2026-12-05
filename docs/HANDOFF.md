# AI Incident Investigator: project handoff (status as of 2026-12-05, after review steps 1 to 3)

Keep this file in the repo as `docs/HANDOFF.md` and in the Claude Project's knowledge. It is the
source of truth for the project's state. For plain-language explanations of every concept used
here, read `docs/LEARNING_GUIDE.md`.

## 0. Status right now
- Paused on purpose after step 3 of the 5-step review plan (section 7). Steps 4 and 5 are next.
- Commits: `9798726` step 1, `0522dc5` step 2, `6bfebb7` step 3. Tag `prereg-v1` points at step 2
  (the pre-registration, made before L1 existed). The tree was clean at `6bfebb7`.
- Tests: 275 passing (`uv run pytest -q`).
- Scenarios: 106 in benchmark/scenarios = 53 incidents x 2 evidence levels.
  Dev: 17 incidents (34 scenarios), unchanged since the first dev run. Test: 36 incidents (72
  scenarios), frozen by hash, never run by any investigator or baseline.
- Still to do by hand: fill the sign-off line at the bottom of docs/results/PREREGISTRATION.md
  and commit it (this is allowed: it does not change the test scenarios or their hash).
- The repo is local only (no GitHub). Back it up on the Mac (zip or Time Machine).

## 1. What this is
A portfolio project for entry-level AI Engineer / Google Cloud AI Engineer interviews: a
platform that investigates why an AI/RAG application failed, tests hypotheses with controlled
experiments, proposes a minimal fix, requires human approval, verifies the fix, and turns
verified incidents into regression tests.

Differentiators: (1) experimental root-cause verification, (2) a reproducible incident
benchmark, (3) verified fixes, and now (4) honest evaluation: no-LLM baselines, a frozen and
pre-registered test split, and leakage guards. Constraints: free-tier LLMs only; model
independence, caching and token tracking; deterministic Python wherever an LLM is not needed;
the LLM emits typed data (Pydantic), never code or shell; evidence and logs are untrusted input.
Keep the target app small; the investigator is the product.

## 2. Working agreement for the assistant
Act as senior AI engineer and mentor. Be direct, challenge weak decisions, do not agree by
default. Build in small pieces and verify code by running it before handing it over. Give FULL
file contents, or a zip unpacked with `unzip -o` into the project root (the assistant builds
each step in a scratch clone and hands over a gitignored zip; it does not edit the repo
directly unless asked). For each piece: what problem it solves, why this design, how to test
it, then pytest tests. Do not quiz the user until they ask. The user must understand every
engineering decision. Never ask for API keys in chat. Wait for the user's "go" between steps.

## 3. Resume on a new machine or account
- Environment: Intel Mac (x86_64), Python 3.12, uv, VS Code. Pinned: torch==2.2.2, numpy<2,
  transformers==4.46.3, sentence-transformers==3.3.1, faiss-cpu. torch 2.2.2 is the last build
  with Intel-Mac wheels. tests/conftest.py and target_app/runtime.py import torch before faiss
  (OpenMP segfault workaround); any script touching faiss must import target_app.runtime first.
- Setup: `uv sync`, then create `.env` (gitignored) with LLM_PROVIDER, LLM_MODEL and the
  provider key. KEY=value, no quotes, no inline comments. Never paste keys into chat.
- Provider: Google AI Studio, Gemini provider, model gemini-3.5-flash-lite. Free-tier limits as
  reported by the user: about 15 requests/minute and about 1,500 requests/day (check AI Studio
  before a big run; failed attempts count). `--pause 5` keeps under the per-minute limit.
- Recorded model responses: benchmark/recorded/ (committed). Use `--cache benchmark/recorded`.
  Replay mode (`--mode replay`) needs no key and makes no calls.
- IMPORTANT: the test-split hash depends on the exact bytes the generator writes. Regenerating
  on another machine or stack (Apple Silicon, other torch) may change floats and therefore the
  hash. Do not regenerate before the test run; the committed scenario files are the frozen set.

## 4. Repository map
target_app/: config.py (RagConfig, frozen; config_hash, index_hash, variant), chunker.py,
embedder.py (SentenceTransformerEmbedder MiniLM; HashingEmbedder(dim, salt) for tests),
index.py (exact FAISS inner product; IndexManifest), service.py (RagService), eval_schema.py,
data.py, evaluate.py (recall@k, MRR), baseline.py, sweep.py.
benchmark/: schemas.py (IncidentEvidence = what an investigator may see; ScenarioLabel =
ground truth; evidence levels and redact(); is_detectable_regression), faults.py (injectors
incl. DriftedEmbedder and older_draft for the test-only families; confounders chunk128,
chunk256, chunk1024, overlap0), grid.py (v2_recipes with the frozen split, held_out_recipes =
test-only, split_map), generate.py, freeze.py (test hash, git checks), probe_stale.py,
tiny_world.py, recorded/.
investigator/: base.py, diagnosis.py (closed labels; truth_label incl. UNSEEN_FAMILY_TRUTH),
render.py, l0.py (namespace "l0-v1"), l1.py (measure() -> Findings, render_findings()),
baselines.py (majority, threshold_rule, rules_only), scoring.py (breakdowns, comparison
tables), runner.py, bench.py (CLI; freeze guard for --split test/all), smoke.py, llm/.
data/: synthetic "Nimbus Billing" corpus (14 docs) and 28 eval questions.
docs/: HANDOFF.md, LEARNING_GUIDE.md, decisions/ (004, 005 in the repo; 001 to 003 written
earlier but not in the repo; 006 drafted, appendix A), results/ (reports, PREREGISTRATION.md).

## 5. Results so far
Healthy baseline (chunk_size 512, overlap 64, top_k 5): 14 docs, 27 chunks, recall@5 1.000,
MRR 0.771.

Dev split, replayed from recordings (34 scenarios = 17 incidents x 2 levels, 0 live calls):

| investigator | correct | incidents | controls | full | metrics_only |
|---|---|---|---|---|---|
| L0 (gemini-3.5-flash-lite, l0-v1) | 28/34 | 18/24 | 10/10 | 17/17 | 11/17 |
| majority (always missing_document) | 12/34 | 12/24 | 0/10 | 6/17 | 6/17 |
| threshold_rule (ADR 004, then missing_document) | 22/34 | 12/24 | 10/10 | 11/17 | 11/17 |
| rules_only (4 rules over L1 measurements) | 34/34 | 24/24 | 10/10 | 17/17 | 17/17 |

What this means:
- Controls 10/10 is free: ADR 004 forces every control below the threshold, so any rule that
  reads the threshold gets them right.
- At metrics_only, L0 ties threshold_rule exactly (same scenarios right and wrong). All of L0's
  advantage comes from reading configs at full evidence.
- L0's 6 misses are all metrics_only: embedding_mismatch 0/3 (abstains, says configs are not
  provided; never mentions the top-score collapse) and retrieval_depth 0/3 (says
  missing_document; never notices every query returned one document). McNemar for full vs
  metrics_only on the same incidents: 6 vs 0 discordant, p = 0.031.
- rules_only 34/34 is by construction (written from dev). It shows the answer is computable
  from the evidence, not that it generalises. Test will say.
- Disclosure: while choosing test recipes in step 2, the assistant saw top-score drops for the
  embedding_drift family before setting rules_only's -0.22 cut (set from the dev gap).

Earlier history: original 5-scenario run 15/15 at full; first evidence-level run full 5/5,
metrics_only 3/5; these motivated benchmark v2.

## 6. Decisions (ADRs)
001 synthetic corpus (the LLM cannot answer from memory). 002 pinned embedding stack. 003
OpenMP clash between faiss and torch. 004 incident definition: a detectable regression is a
recall or MRR drop of at least 0.10 versus baseline; truth comes from the injector, never the
threshold; every fault must cross it and every control must not; the loader refuses scenarios
that violate this. 005 stale_index (chunk-config drift) deferred. 006 incident-to-regression
loop, drafted (appendix A). Worth writing as ADRs next: 007 baselines are mandatory in every
report; 008 frozen, pre-registered test split.

## 7. The review plan (set by the user on 2026-12-05)
1. DONE. Baselines: majority and threshold_rule in every bench report; incident-only
   attribution per family and level; correct / abstained / wrong counted separately.
2. DONE. Test split frozen and enlarged to 6 incidents per family (36): retrieval_depth,
   missing_document, embedding_mismatch, controls, plus two families never in dev:
   embedding_drift (query encoder is another revision of the same model; truth
   embedding_mismatch) and stale_corpus (index built from an older snapshot where 4 to 6 docs
   were drafts; truth stale_index). docs/results/PREREGISTRATION.md holds the hash
   e64d0a16761220b8e59741aa66b7a008fc2d6192a71bf840b21f4ca54f22d999, the planned comparisons
   and what counts as L1 failing. `bench --split test` (and `all`) refuses unless the tree is
   clean, HEAD is at a tag, and the hash matches; the report records tag, commit and hash.
3. DONE. L1 measurements only (typed numbers with baseline values; guard test bans cause
   words); frozen rules_only classifier added as a baseline.
4. NEXT. Dev ablation ladder in one session, live: l0-v1 (already recorded, 0 calls),
   l0-v2 (prompt fix: always rank hypotheses even when abstaining; check whether the "do not
   guess withheld fields" note causes abstentions), l0-v2+L1 (render_findings appended to the
   evidence). About 68 to 102 live calls. Check the AI Studio quota first. Build l0-v2 and the
   L1 investigator as new namespaces so l0-v1 recordings stay valid.
5. THEN. Commit, tag (for example test-run-1), run --split test once for every investigator,
   and publish whatever it shows against the pre-registered criteria. Budget: about 72 calls
   per LLM investigator on test, about 216 for the three.
Out of scope for now: LangGraph, OpenTelemetry, prompt injection, combined faults.

## 8. Known weaknesses
28 eval questions (one question = 0.036 recall); faults are injected, not natural; incidents
are few and the two levels of one incident are paired, not independent; with full metadata
most faults are readable from the configs; the L0 prompt lists the label taxonomy
(closed-world, easiest version); all 6 stale_corpus incidents sit right at the threshold
(recall -0.107); the test split has limited statistical power (5 of 5 discordant incidents are
needed for p < 0.05); production has no gold labels while our evidence assumes a labelled eval
run; free-tier models are noisy; cached calls record zero latency.

## 9. Roadmap after the review plan
Taxonomy-withheld ablation (l0-open); stronger confounders; L3 experiment runner (typed
ExperimentSpec over whitelisted knobs, deterministic sandbox runner, verdict from measured
recovery); fix, human approval, verification and regression capture (ADR 006); ingestion logs
(brings chunk-config stale_index back); prompt-injection scenarios; longer documents; combined
faults; LangGraph for the approval pause; OpenTelemetry as the evidence format; Docker; Cloud
Run; README and write-up.

## Appendix A: ADR 006 (incident-to-regression loop), draft
Context: evaluation runs before release, but production incidents still occur. The
investigator should make each diagnosed incident permanently harder to repeat.
Decision: after a fix is verified, the system proposes (a) new eval cases and (b) deterministic
pre-deploy checks. A human approves each one. Every addition records provenance (incident id,
date, reason). Eval sets are versioned and the baseline is recomputed per version. A held-out
slice is never tuned against. A proposed test is accepted only if it fails on the faulty system
and passes on the fixed one.
Limits: this reduces repeats of known failure classes, not novel ones. Production has no gold
labels, so new eval cases need human-verified labels.

## Appendix B: first message for the next chat
"Continue the AI Incident Investigator project. Read docs/HANDOFF.md and follow its working
agreement. My latest `uv run pytest -q` result is: [paste]. We are at step 4 of the review plan
(section 7). My AI Studio daily limit for gemini-3.5-flash-lite is: [number]. Start by designing
l0-v2 and the L1 investigator; do not make live calls until I say go."
