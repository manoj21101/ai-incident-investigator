# AI Incident Investigator: project handoff

Put this file in the repo as `docs/HANDOFF.md`, upload it to the new Claude Project's
knowledge, and paste the "First message" at the bottom into the first chat.

## 1. What this is
A portfolio project for entry-level AI Engineer / Google Cloud AI Engineer interviews: a
platform that investigates why an AI/RAG application failed, tests hypotheses with
controlled experiments, proposes a minimal fix, requires human approval, verifies the fix,
and turns verified incidents into regression tests.

Differentiators: (1) experimental root-cause verification, (2) a reproducible incident
benchmark, (3) verified fixes. Constraints: free-tier LLMs only; model independence,
caching and token tracking; deterministic Python wherever an LLM is not needed; the LLM
emits typed data (Pydantic), never code or shell; evidence and logs are untrusted input.
Keep the target app small; the investigator is the product.

## 2. Working agreement for the assistant
Act as senior AI engineer and mentor. Be direct, challenge weak decisions, do not agree by
default. Build in small pieces and verify code by running it before handing it over. Give
FULL file contents (create files in VS Code; pasting long code into the terminal corrupts
it), or a zip unpacked with `unzip -o` into the project root. For each piece: what problem
it solves, why this design, how to test it, then pytest tests. Do not quiz the user until
they ask. The user must understand every engineering decision.

## 3. Resume on a new machine or account
- Environment: Intel Mac (x86_64), Python 3.12, uv, VS Code. Pinned: torch==2.2.2,
  numpy<2, transformers==4.46.3, sentence-transformers==3.3.1, faiss-cpu (torch 2.2.2 is
  the last build with Intel-Mac wheels). tests/conftest.py and target_app/runtime.py import
  torch before faiss (OpenMP segfault workaround); any script touching faiss must import
  target_app.runtime first. On Apple Silicon or Linux the pins may be relaxable.
- Setup: `uv sync`, then create `.env` (gitignored) with LLM_PROVIDER, LLM_MODEL and the
  provider key. Values are KEY=value with no quotes and no inline comments. Never paste keys
  into chat. `.env.example` is committed.
- Provider: Google AI Studio via the Gemini provider; model gemini-3.5-flash-lite worked.
  OpenRouter free models were rate-limited upstream (shared pools; ~50 requests/day cap and
  failed attempts count). The user reported about 15 requests/minute and 500 to 1,500
  requests/day for the Gemini free tier (unverified; check AI Studio).
- Recorded LLM responses live in `.cache/llm` (gitignored). They are the benchmark's
  recordings: copy that folder when moving machines, or commit it as `benchmark/recorded/`.
  Cache keys are independent of the folder, so copying files is enough. They contain prompts
  and model output, never keys.
- Tests: `uv run pytest -q`.

## 4. Repository map
target_app/: config.py (RagConfig, frozen; config_hash, index_hash, variant), chunker.py,
embedder.py (Embedder protocol; SentenceTransformerEmbedder MiniLM; HashingEmbedder(dim,salt)
for tests), index.py (exact FAISS; IndexManifest; search_vector), service.py (RagService),
eval_schema.py, data.py, evaluate.py (recall@k, MRR), baseline.py, sweep.py.
benchmark/: schemas.py (IncidentEvidence = what the investigator may see, ScenarioLabel =
ground truth, Scenario, evidence levels and redact(), is_detectable_regression),
faults.py (injectors, confounders, recipe_key, scenario_id, build_scenarios), grid.py (the
recipe grid and dev/test split assignment), generate.py (writes benchmark/scenarios),
probe_stale.py, tiny_world.py (6-doc synthetic world for tests).
investigator/: base.py (Investigator protocol, InvestigationResult), diagnosis.py (closed
labels, Diagnosis schema, truth_label), render.py (compact fenced evidence text), l0.py
(baseline investigator, namespace "l0-v1"), scoring.py, runner.py, bench.py (CLI),
smoke.py (real-call check), llm/ (types, fake provider, cache with read_write/replay/record
modes, client with backoff, call budget and structured-output repair, providers, env).
data/: synthetic "Nimbus Billing" corpus (14 docs) and 28 eval questions.
docs/decisions/: ADRs 001 to 005 written; 006 drafted (see section 6).

## 5. Results so far
Healthy baseline (chunk_size 512, overlap 64, top_k 5, config 380c31249366): recall@5 1.000,
MRR 0.771.
L0 (gemini-3.5-flash-lite, prompt l0-v1, closed-world labels):
- full evidence, 5 scenarios, 3 repeats: 15/15 correct (agreement 1.00; at temperature 0
  repeats add nothing, so use --repeats 1).
- evidence levels (10 scenarios, 1 repeat): full 5/5, metrics_only 3/5. Misses: an
  embedding_mismatch where it abstained and gave no alternative hypotheses, and a
  retrieval_depth it called missing_document (true cause absent from its top 3).
Conclusion: the original benchmark was too easy (ceiling effect), which motivated v2.

Original five scenarios: no_fault (control), red_herring (control: chunk_size 128, recall
0.929, MRR 0.875, not an incident), retrieval_depth (top_k=1: recall 0.607), missing_document
(2 docs: recall 0.857), embedding_mismatch (recall 0.321, MRR 0.164). stale_index is
deferred (ADR 005): chunk-config drift never crossed the threshold on 10 probed configs.

## 6. Decisions (ADRs)
001 synthetic corpus (the LLM cannot answer from memory). 002 pinned embedding stack.
003 OpenMP clash between faiss and torch. 004 incident definition: a detectable regression
is a recall or MRR drop of at least 0.10 versus baseline; ground truth comes from the
injector, never from the threshold; every fault scenario must cross it and every control
must not; the loader refuses scenarios that violate this. 005 stale_index deferred.
006 (draft, not yet written to docs/decisions): incident-to-regression loop. After a
verified fix, propose new eval cases and deterministic pre-deploy checks; a human approves
each; eval sets are versioned with provenance and a held-out slice; a proposed test is
accepted only if it fails on the faulty system and passes on the fixed one. It reduces
repeats of known failure classes only; production has no gold labels.

## 7. Benchmark v2 (4a done, 4b built)
4a (done): evidence levels. "full" shows configs, manifests and the query embedder.
"metrics_only" removes them from the data itself (fields are None) and reports the observed
k as the baseline's k so a lowered top_k is not leaked. Full-evidence prompts are
byte-identical to the recorded ones (golden-hash tests), so recordings stay valid.
4b (code finished, tests passing, NOT yet run by the user): a recipe grid of 26 incidents x
2 evidence levels = 52 scenarios: the 5 base incidents; retrieval_depth top_k 2 and 3;
missing_document seeds 1 to 3 plus 3-doc variants; two other wrong embedders; 7 confounded
faults (a real fault plus a harmless chunk_size change, truth stays the real fault); and 5
harmless_change controls (top_k 8 or 10, chunk_size 256 or 1024, overlap 0). Invalid recipes
are excluded and listed (--strict makes that an error). Scenarios carry a dev/test split
assigned per incident (both levels share it), stratified by family, a third is test.
Next commands: `uv run python -m benchmark.generate`, then
`uv run python -m investigator.bench --repeats 1 --max-live-calls 60 --pause 5`
(default split is dev; run `--split test` only at the end and never tune on it).

## 8. Known weaknesses
28 eval questions is small (one question = 0.036 recall); faults are injected, not natural;
26 incidents is not 52 independent samples; with full metadata the faults are nearly readable
from the evidence; the L0 prompt lists the fault taxonomy (closed-world, easiest version);
L0 gives no alternative hypotheses when it abstains (a prompt weakness, fix in a new
namespace such as l0-v2, which re-spends quota); production has no gold labels while our
evidence assumes a labelled eval run; free-tier models are noisy; cached calls record zero
latency so replay hides latency.

## 9. Roadmap
- Run 4b: generate, run L0 on dev, read the misses and rationales.
- Taxonomy-withheld ablation (l0-open) to measure how much the closed label list helps.
- Prompt fix: always rank hypotheses even when abstaining (namespace bump).
- L1: deterministic evidence tools (behavioral signatures such as retrieved count per query,
  failure concentration by gold document, score collapse; manifest diff), then an LLM
  reasons over the findings.
- L3: experiment runner. The LLM emits a typed ExperimentSpec over whitelisted knobs; a
  deterministic sandbox runner executes it; verdict from measured recovery.
- Fix, human approval, verification and regression capture (ADR 006).
- Ingestion logs in the evidence (brings stale_index back), prompt-injection scenarios,
  longer multi-topic documents so chunking matters, combined faults.
- LangGraph for the approval pause, OpenTelemetry as the evidence format, Docker, Cloud Run,
  write-up and README.

## 10. First message for the new chat
"Continue the AI Incident Investigator project. Read docs/HANDOFF.md (uploaded to project
knowledge) and follow its working agreement. Current state: 4b code is built and tested but
I have not yet run it. My latest `uv run pytest -q` result is: [paste]. Start by walking me
through running the 4b generator and the L0 dev-split benchmark, and help me interpret the
output."
