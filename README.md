# AI Incident Investigator

**When a RAG app quietly gets worse, why?** This project breaks a small RAG app in known ways,
lets an AI investigator diagnose each incident, proposes a fix that a human approves, verifies
the fix, and grades the investigator honestly against no-AI baselines on a frozen,
pre-registered test set.

The main result is uncomfortable, and I report it as it came out: **four simple rules over
deterministic measurements beat every LLM version on the held-out test set**. The LLM beats a
one-line threshold rule and never raises a false alarm, but when every query returned a single
document it still blamed missing documents, 6 times out of 6, even with that fact written in
its input.

---

## The problem

Retrieval regressions are silent. A config push lowers `top_k`, a re-index drops documents, or
a service starts embedding queries with a different model. The app keeps answering, just worse.
An on-call engineer sees a metric drop and has to work out *why*. Can an LLM do that
triage, and how would you know if it really can?

## How it works

```mermaid
flowchart LR
    A[RAG app<br/>MiniLM + exact FAISS<br/>recall@5 1.00, MRR 0.77] --> B[Fault injector<br/>known cause]
    B --> C[Evidence<br/>metrics, per-question results,<br/>configs at the full level only]
    C --> D[L1 measurements<br/>deterministic numbers,<br/>no conclusions]
    C --> E[Investigator<br/>LLM L0 or rules]
    D --> E
    E --> F[Diagnosis<br/>typed JSON, closed label list]
    F --> G[Whitelisted fix<br/>human approves]
    G --> H[Verify<br/>re-run the eval]
    F --> I[Grade vs truth<br/>benchmark]
```

1. **Target app** (`target_app/`): 14 synthetic "Nimbus Billing" docs, 28 eval questions with
   gold documents, MiniLM embeddings, exact FAISS search. A synthetic corpus means the LLM cannot
   answer from memory.
2. **Benchmark** (`benchmark/`): fault families (retrieval_depth, missing_document,
   embedding_mismatch, plus two test-only families) and controls (harmless changes that must be
   called `no_incident`). A fault counts as an incident only if recall or MRR drops by at
   least 0.10 (ADR 004).
3. **Evidence levels**: `full` shows configs and index manifests. `metrics_only` removes them
   from the data itself, so the investigator must reason from symptoms.
4. **Investigators** (`investigator/`):
   - **L0**: Gemini with one prompt, returning a typed `Diagnosis`. It comes in three versions:
     v1, v2 (prompt fix) and v2+L1.
   - **L1**: deterministic measurements (documents per query, gold documents never returned,
     top-score change). They are numbers only, and a test fails if any cause word leaks in.
   - **Baselines**: majority class, threshold rule, and `rules_only` (four rules over L1).
5. **Fix loop** (`app/live.py`): a diagnosis maps to a whitelisted fix (restore top_k, re-index,
   pin the query embedder). A human approves it, then the eval re-runs to verify. A wrong fix
   fails verification and is flagged for escalation.

## Run it

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and a free Google AI Studio key for
the LLM parts. The stack is pinned for Intel Macs (torch 2.2.2, `numpy<2`).

```bash
uv sync --group demo
```
```bash
cp .env.example .env   # then paste your key after GEMINI_API_KEY= (never commit .env)
```
```bash
uv run pytest -q   # 302 tests
```

**Live demo** (ask, break, investigate, approve fix, verify):
```bash
uv run streamlit run app/demo.py
```
The app runs on localhost only. LLM calls are cached. If Gemini fails, answers fall back to
extractive answers and the investigator falls back to `rules_only`, and the page says which
path it used. An "Offline" toggle makes no new calls at all.

**Re-score the benchmark from the recorded responses** (no key, no calls):
```bash
uv run python -m investigator.bench --investigator l0-v2-l1 --repeats 1 --mode replay --cache benchmark/recorded --pause 0
```
```bash
uv run python -m investigator.prereg   # rewrites docs/results/TEST_RESULTS.md from the test reports
```
```bash
uv run python -m benchmark.freeze      # checks the test set still matches the pre-registered hash
```

## Results

Model: gemini-3.5-flash-lite, temperature 0, free tier. All test numbers come from one run at
tag `test-run-1`, scored by `investigator/prereg.py` exactly as written in
[`docs/results/PREREGISTRATION.md`](docs/results/PREREGISTRATION.md).

**Held-out test set** (36 incidents x 2 evidence levels; 30 incidents and 6 controls per level):

| investigator | correct (72) | controls (12) | incidents, full (30) | incidents, metrics only (30) |
|---|---|---|---|---|
| **rules_only** (no AI, 4 rules over L1) | **60** | 12 | 24 | **24** |
| L0 v2 + L1 (LLM + measurements) | 56 | 12 | **26** | 18 |
| L0 v1 (LLM) | 54 | 12 | 24 | 18 |
| L0 v2 (LLM, prompt fix) | 49 | 12 | 22 | 15 |
| threshold rule (no AI) | 24 | 12 | 6 | 6 |
| majority class (no AI) | 12 | 0 | 6 | 6 |

**Pre-registered hypotheses** (metrics only, paired, exact one-sided McNemar):

| hypothesis | result | p |
|---|---|---|
| H1: L1 measurements help the LLM | **not supported**, 4 incidents better and 1 worse, so **L1 failed** | 0.19 |
| H2: the LLM beats the threshold rule | supported, 12 vs 0 | 0.0002 |
| H3: the LLM beats rules_only | no, rules_only got 6 incidents the LLM missed and the LLM got none it missed | 1.0 |

**By fault family** (incidents correct at full / metrics only, out of 6):

| family | L0 v2 + L1 | rules_only | in dev? |
|---|---|---|---|
| retrieval_depth | 6 / **0** | 6 / 6 | yes |
| missing_document | 6 / 6 | 6 / 6 | yes |
| embedding_mismatch | 6 / 6 | 6 / 6 | yes |
| embedding_drift | 6 / 6 | 6 / 6 | **no** |
| stale_corpus | 2 / 0 | 0 / 0 | **no** |

What it means:
- **The LLM does not reason from facts it is given.** For retrieval_depth at metrics only, L1
  states that every query returned one document while k is 5. The LLM answered
  `missing_document` every time.
- **Measurements generalise better than the prompt.** L1's features handled the unseen
  embedding_drift family. A prompt fix that helped on dev (31 vs 28 of 34) lost on test
  (49 vs 54 of 72).
- **Unseen failure types remain the open problem.** Nobody diagnosed stale_corpus at metrics
  only. Testing hypotheses with experiments (L3, below) is the natural next step.
- **Controls are free by construction.** Every investigator that reads the threshold gets all 12
  right, which is why accuracy is reported against baselines, not alone.

Dev-split results and every report: [`docs/results/`](docs/results/).

## How the evaluation stays honest

- **Baselines in every report**: majority class, threshold rule and `rules_only` are scored on
  the same scenarios as the LLM.
- **Dev/test split**: everything was designed on dev. Both evidence levels of one incident share
  a split.
- **Frozen, pre-registered test set**: a SHA-256 hash of the 72 test files, the planned
  comparisons and the failure criteria were committed and tagged (`prereg-v1`) before L1 existed.
  `bench --split test` refuses to run unless the tree is clean, HEAD is at a tag, and the hash
  matches.
- **Unseen families**: two fault types appear only in test.
- **Leakage guards**: scenario ids are opaque hashes, withheld fields are deleted from the
  data, a lowered top_k is not revealed through the observed k, and L1 output is tested for
  cause words.
- **Paired statistics**: exact McNemar on incidents, with the power limits stated in advance.
- **Reproducible**: every LLM response is recorded (`benchmark/recorded/`), so the whole benchmark
  replays with no key.
- **Safe by design**: the LLM emits typed data only, never code. Evidence is fenced as untrusted
  input, and fixes come from a whitelist with human approval.

## Limitations

- Small: 14 documents and 28 questions (one question moves recall by 0.036), and 30 test
  incidents per level, so only large effects can reach significance.
- Faults are injected, not observed in production. The label list is closed (the easiest
  version of the task).
- Production has no gold labels, while this evidence assumes a labelled eval run.
- All 6 stale_corpus incidents sit just past the threshold (recall -0.107).
- The run uses one free-tier model at temperature 0, and other models may behave differently.
- I saw some embedding_drift numbers while designing the test set, before I set rules_only's
  cut-off. The cut-off came from dev only, but I disclose this.

## What I learned

- **A number without a baseline proves nothing.** 82% looked good until a one-line rule
  scored 65% and tied the LLM on the hard cases.
- **Write the success criteria before you see results.** The pre-registration turned "L1 might
  help" into a test that could fail, and it did.
- **Held-out data changes conclusions.** My dev "improvement" reversed on test.
- **LLMs can ignore facts that are in their context.** Giving the model the right number
  is not the same as the model using it. Deterministic code should do what deterministic
  code can do.
- **Engineering for failure matters.** Rate limits, 503s and dropped TLS connections all
  happened. Caching, call budgets, clean aborts and fallbacks kept every run recoverable.

## Repository map

| path | what |
|---|---|
| `target_app/` | RAG app: config, chunker, embedders, FAISS index, service, evaluation |
| `benchmark/` | fault injectors, recipe grid and splits, generator, freeze and hash checks, scenarios, recordings |
| `investigator/` | L0, L1, baselines, scoring, runner, bench CLI, pre-registered analysis, LLM client |
| `app/` | Streamlit demo: live tab (`live.py`, `live_tab.py`) and results tabs |
| `docs/` | handoff, learning guide, decisions (ADRs), results and pre-registration |
| `data/` | synthetic corpus and eval questions |

## Next steps

L3 experiment runner (the LLM proposes a typed experiment, a sandbox runs it, and the verdict
comes from measured recovery). Turning verified incidents into regression tests (ADR 006).
Ingestion logs as evidence. Prompt-injection scenarios. Deployment on Cloud Run.
