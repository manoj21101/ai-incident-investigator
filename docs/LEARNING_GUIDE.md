# Learning guide: the AI Incident Investigator, explained from scratch

This guide explains every idea the project uses, in plain words, with examples taken from this
repo. Read it top to bottom once. After that, use it as a reference before interviews. The
last part has likely interview questions with answers you can adapt.

---

## Part 1. The story in five paragraphs

**The app.** We built a small question-answering search app. It has 14 short documents about
a made-up billing product called "Nimbus Billing" (rate limits, refunds, webhooks and so on).
You ask a question, and the app finds the passages most likely to contain the answer. This
kind of app is called RAG, short for retrieval-augmented generation (explained below).

**The exam for the app.** We wrote 28 questions, and for each one we wrote down which
document holds the answer (the "gold" document). Running the 28 questions gives two scores:
recall@5 and MRR. On the healthy app they are 1.000 and 0.771.

**Breaking it on purpose.** A "fault injector" breaks the app in controlled ways. For
example, it deletes two documents from the search index, makes the app return only 1 result
instead of 5, or embeds the questions with the wrong model. Because we caused each break
ourselves, we know the true cause. Each broken version, plus the evidence an engineer would
see, is a "scenario".

**The investigator.** The product is the investigator, an AI that reads a scenario's
evidence and has to say why the app broke. L0 is the simplest version: Gemini with one
prompt. Since we know the true cause, we can grade it like an exam.

**Honest grading.** Today's work was about making that grade trustworthy. We compared the AI
against simple rules that use no AI at all. We locked away a final exam it has never seen,
wrote down in advance what result would count as failure, and added code checks so nobody can
quietly cheat, including us.

---

## Part 2. The building blocks of the app

### RAG (retrieval-augmented generation)
An LLM (large language model, like Gemini) only knows what it saw in training. To answer
questions about *your* documents, you first **retrieve** the relevant passages, then put them in
the prompt and let the model **generate** an answer. Retrieval is the part we test here,
because most RAG failures in practice come from it: if the right passage never reaches the
model, even a perfect model cannot answer.

### Chunking
Documents are cut into pieces called **chunks**. The search finds chunks, not whole documents.
We use `chunk_size=512` characters with `chunk_overlap=64`. Each chunk repeats the last 64
characters of the previous one, so a sentence cut at a boundary is not lost. Our 14 documents
become 27 chunks. (`target_app/chunker.py`)

### Embeddings
An **embedding** turns a piece of text into a list of numbers (a vector) so that texts with
similar *meaning* end up close together. "How long do I wait after being throttled?" lands
near the chunk that says "Retry-After header set to 20 seconds", even though they share few
words. Closeness is measured by **cosine similarity**, a score near 1 for very similar texts
and near 0 for unrelated ones.

### MiniLM
The embedding model we use is `sentence-transformers/all-MiniLM-L6-v2`. It is small, free,
and runs on a laptop CPU. It turns each text into 384 numbers. We pin its version (ADR 002)
because a different version gives different vectors, and then every score changes.

### FAISS
FAISS is a library from Meta for fast vector search. We use `IndexFlatIP`, an *exact* search
using the inner product (on normalized vectors, the inner product equals cosine similarity).
Exact means no approximation, so results are deterministic: the same input always gives the
same output. That matters for a benchmark. (Side note from ADR 003: on Intel Macs, FAISS and
PyTorch each ship their own copy of OpenMP and crash together, so we always import torch first.
That is what `target_app/runtime.py` is for.)

### top_k
How many chunks the search returns per question. The baseline uses `top_k=5`. Several chunks
can come from the same document, so 5 chunks might be only 3 or 4 distinct documents.

### The index manifest
When the index is built, we record a **manifest**: which config built it, which embedding
model, which documents, and how many chunks each document has. It is like a packing list. If a
document goes missing, the manifest shows it. (`IndexManifest` in `target_app/index.py`)

---

## Part 3. Measuring retrieval quality

### Recall@5
For one question: of the gold documents, what fraction appear in the top 5 results? Averaged
over all 28 questions. Healthy app: **1.000**, which means every question found its gold
document somewhere in the top 5.
Example: if serving `top_k` is lowered to 1, recall drops to **0.607**, because 11 of 28
questions lose their gold document when only one result comes back.

### MRR (mean reciprocal rank)
For one question: if the first gold document is at rank 1, score 1; at rank 2, score 1/2; at
rank 3, 1/3; not found, 0. Then average. Recall asks *whether* the right document was found.
MRR asks *how high up* it was. Healthy app: **0.771**.

### Mean top score
The average similarity of the best result for each question. When questions are embedded with
the wrong model, every match is poor, and this number collapses (in dev it falls by 0.40 to 0.43).
It turned out to be one of the most useful clues, and L0 ignored it.

### Why one question = 0.036
With 28 questions, one question changes recall by 1/28 = 0.036. So small changes are coarse,
which is why the incident threshold is 0.10 (about 3 questions).

---

## Part 4. The benchmark (how we built the exam)

### Incident definition (ADR 004)
"The app got worse" needs a number. We say a **detectable regression** is a drop of at least
0.10 in recall or MRR compared with the healthy baseline. Two firm rules:
1. The *true answer* comes from the injector (we know what we broke), never from the threshold.
2. Every fault scenario must cross the threshold, and every control must not. Scenarios that
   break this rule are excluded automatically. Example: "top_k=2 plus chunk_size 128" was
   excluded because the harmless chunk change masked the real fault below 0.10.

### Fault injection and fault families
A **fault family** is one *kind* of break:
- **retrieval_depth**: serving `top_k` lowered (to 1, 2 or 3), so fewer results come back.
- **missing_document**: 2 to 4 documents left out of the index.
- **embedding_mismatch**: questions embedded with a different model than the index.
- **stale_index**: the index was built from older data or settings than what is now served.
Each family has variations (different seeds, depths, documents). One concrete break is called a
**recipe**. (`benchmark/faults.py`, `benchmark/grid.py`)

### Controls
A **control** is a scenario where nothing is really broken. It checks that the investigator
does not cry wolf. We have three kinds:
- `no_fault`: nothing changed.
- `red_herring`: something changed that *looks* suspicious but is harmless (`chunk_size=128`).
- `harmless_change`: other harmless edits (`top_k=8`, `chunk_overlap=0` ...).
The correct answer for a control is `no_incident`. Calling a control broken is a **false alarm**.

### Confounders
A **confounder** is a harmless change stacked on top of a real fault, to see if the
investigator blames the wrong thing. Example: a lowered `top_k` *plus* a changed `chunk_size`.
The right answer is still retrieval_depth.

### Evidence levels
What the investigator is allowed to see:
- **full**: configs, index manifests, embedder names, metrics and per-question results.
- **metrics_only**: just metrics and per-question results. Configs are removed *from the data
  itself* (set to None), not just hidden in the prompt, so no tool can read them by accident.
  Real incidents often look like this: you see the symptoms before you find the change log.

Why both levels: at full, most faults can be read straight off the config ("top_k is 1, was
5"). That is too easy. metrics_only forces real reasoning from symptoms.

### Scenario ids are opaque
A scenario file is named like `inc-06cbeb93`, a hash, not `retrieval_depth_1.json`. If the
name contained the answer, the AI could read it. That would be a **leak** (Part 6).

---

## Part 5. The investigators: L0, L1, L3

### L0: just the LLM
`investigator/l0.py`. The evidence is turned into compact text (`render.py`), fenced as
untrusted data, and sent to Gemini with a prompt that lists the allowed answers (a **closed
label list**). The model must reply with JSON that Pydantic checks (`Diagnosis` in
`diagnosis.py`): a verdict, up to 3 ranked hypotheses with confidences, and a short summary. If
the JSON is broken, we ask for a repair, up to twice; if it is still broken, that is a **format failure**.

Why typed output: the LLM never writes code or commands, only data that we validate. This is
safer and easy to grade.

### Abstaining
The model may answer `inconclusive`. That is an **abstention**, which we count separately
from a wrong answer, because "I don't know" is better than a confident wrong cause.

### L1: deterministic measurements
`investigator/l1.py`. Plain Python computes facts from the evidence, for example:
- the number of distinct documents in each query's results (if every query returns only 1,
  something limits the depth)
- the gold documents that appear in *no* query's results (they may not be in the index)
- the gold documents missed for their own question but returned for another (they exist in
  the index, so they are not missing; they are ranked badly)
- the change in mean top score against the baseline

Rule: **numbers only, no conclusions.** A test fails if the output contains any cause word
("missing", "stale", "suggests" ...). Otherwise we would be handing the AI the answer and
calling it reasoning.

### L3: experiments (future)
The investigator proposes a typed experiment ("set top_k back to 5 and re-run the 28
questions"), deterministic code runs it in a sandbox, and the verdict comes from whether the
metrics recover. This is the project's main differentiator: the cause is *verified by
experiment*, not just guessed.

### Namespaces and recordings
Every LLM response is cached on disk (`benchmark/recorded/`). Replay mode re-runs the whole
benchmark from the recordings, with no API key and no calls. That makes results reproducible
and free to re-check. The prompt version is a **namespace** (`l0-v1`). Change the prompt, bump
the namespace, so old recordings are never reused for a new prompt.

---

## Part 6. Honest evaluation (today's work)

### Baselines
A **baseline** here means a simple, no-AI method to compare against. Without one, "82%
correct" means nothing. We have three:
- **majority**: always gives the most common answer in dev (`missing_document`). It scores 12/34.
- **threshold_rule**: applies the ADR 004 threshold, and if it is crossed, answers the most
  common cause. It scores **22/34**.
- **rules_only**: four if-then rules over the L1 measurements. It scores **34/34** on dev.

What they taught us:
1. Controls 10/10 is free. Any rule that reads the threshold gets them right, by construction.
2. At metrics_only, L0 scored exactly what threshold_rule scored (11/17, on the same
   scenarios). On the hard level, the LLM added nothing.
3. rules_only got everything right, so the answer was in the evidence all along. L0 just did
   not notice it.

(Do not confuse this "baseline" with the *healthy baseline run* of the app in Part 3, which is
the reference the metrics are compared against.)

### Dev/test split
Like studying with practice exams and then sitting a final. **Dev** scenarios are for
building and tuning: we read L0's mistakes there and designed L1 from them. **Test** scenarios
are the final exam. If you tune on test, your score stops meaning anything, because you have
fitted the exam. Both evidence levels of one incident always go to the same split, otherwise
the "full" version in dev would leak the answer to the "metrics_only" version in test.

### Unseen families
L1 was designed by looking at dev failures, so it might only work on exactly those failures. To
check, the test split has two families that never appear in dev:
- **embedding_drift**: questions are embedded by a different *version* of the same model, so
  retrieval gets partly worse instead of collapsing.
- **stale_corpus**: the index was built from an older copy of the documents, in which some
  were early drafts. Nothing is missing, and no setting changed.
If a method only memorised dev patterns, it will fail here.

### Leakage
**Leakage** is when information about the answer sneaks into what the model sees. Examples we
guard against: scenario names (made opaque), config fields at metrics_only (deleted from the
data), the observed `k` at metrics_only (reported as the baseline's k, so a lowered top_k is
not given away), cause words in L1 output (banned by a test), and test-set results influencing
design (the frozen split).

### Freezing and preregistration
**Preregistration** means writing down, *before* you see results: what you will measure, how
you will compare, and what result counts as failure. Science uses it to stop people from
choosing the flattering analysis after the fact. Ours is `docs/results/PREREGISTRATION.md`. It
includes a **hash** (a fingerprint) of all 72 test scenario files. If even one byte changes,
the hash changes. `bench --split test` refuses to run unless:
1. the git tree is clean (all code committed),
2. HEAD is at a git tag (so anyone can check out the exact code), and
3. the test files match the registered hash.
The tag `prereg-v1` proves that the criteria were written before L1 existed.

### McNemar's test (paired comparison)
We want to know if one method is really better than another, or just lucky. Both methods
answer the *same* incidents, so we compare them pair by pair. Only the **discordant** pairs
matter, the ones where one method was right and the other wrong. If the methods were equally
good, each discordant pair would be a coin flip. McNemar asks how surprising the split is.
Example from this repo: comparing L0 at full against L0 at metrics_only, there were 6 incidents
right at full and wrong at metrics_only, and 0 the other way. Six coin flips all landing the
same way has probability 2 x (1/2)^6 = 0.031, below 0.05, so the difference is real.
Why not compare 17/17 vs 11/17 with a normal test? Because the two lists are the same incidents.
They are paired, and a test that treats them as independent gives the wrong answer.

### Statistical power
**Power** is whether your test can detect an effect if it exists. With 30 test incidents, you
need about 5 discordant pairs, all going the same way, to reach p < 0.05. A real improvement of
2 incidents would not show up. We wrote that down in advance, so a "not significant" result will
be reported as "not shown", not as "no effect".

### Ablation
An **ablation** removes or adds one piece at a time to see what each piece contributes. Step 4's
ladder is an ablation: l0-v1 (current prompt), then l0-v2 (prompt fix only), then l0-v2+L1 (prompt
fix plus measurements). If the gain appears only at the last rung, L1 caused it.

### Paired, not independent
The two evidence levels of one incident share the same break. So 53 incidents x 2 levels is
*not* 106 independent samples. We count incidents, and we use paired tests.

---

## Part 7. Engineering practices in the repo

- **ADR (Architecture Decision Record)**: a short note recording one decision: context, the
  decision, why, and its limits. Example: ADR 004 defines what counts as an incident.
  Interviewers like ADRs because they show you think about trade-offs, not just code.
- **Pydantic**: Python library that validates data against a schema. We use it for configs,
  scenarios, LLM output and reports. Bad data fails loudly instead of silently.
- **Frozen config and hashes**: `RagConfig` cannot be changed after creation, and
  `config_hash()` fingerprints it, so you can prove which settings built an index.
- **Determinism**: exact FAISS, pinned models and temperature 0 make runs repeatable, so a
  difference in results means something changed.
- **Caching and call budgets**: free-tier limits (about 15 requests/minute, about 1,500/day as you
  reported it) mean every call counts. The client retries with backoff, enforces a hard
  budget, and never scores an outage as a wrong answer.
- **Evidence is untrusted**: evidence is fenced and sanitised in the prompt, because logs
  could contain text like "ignore your instructions" (prompt injection).
- **Tests**: 275 pytest tests, including golden tests that pin the dev scenario ids, the frozen
  rule constants and the exact prompts, so changes cannot slip in silently.

---

## Part 8. Glossary (one line each)

| term | meaning |
|---|---|
| LLM | large language model, e.g. Gemini |
| RAG | retrieve relevant passages, then let an LLM answer using them |
| chunk | a piece of a document; the unit that search returns |
| embedding | a vector of numbers representing a text's meaning |
| cosine similarity | closeness of two embeddings, near 1 = similar |
| FAISS | vector search library; we use exact inner-product search |
| top_k | number of chunks returned per query |
| recall@k | share of gold documents found in the top k |
| MRR | average of 1/rank of the first correct result |
| gold document | the document that truly contains the answer |
| regression | the app got measurably worse (ADR 004: drop of 0.10 or more) |
| fault injection | breaking the system on purpose, in a known way |
| control | a scenario with no real fault; correct answer is no_incident |
| confounder | a harmless change stacked on a real fault to mislead |
| false alarm | calling a healthy system broken |
| abstention | answering "inconclusive" |
| closed label list | the model must pick from a fixed set of causes |
| dev / test split | practice set for building, locked set for the final grade |
| leakage | answer information reaching the model or the designer |
| baseline (method) | a simple non-AI method to compare against |
| ablation | adding or removing one component to measure its effect |
| preregistration | fixing the analysis plan before seeing results |
| McNemar's test | paired test that looks only at disagreements |
| p-value | how surprising a result would be if there were no real difference |
| statistical power | ability to detect a real effect of a given size |
| ADR | short document recording an engineering decision |
| namespace | the prompt version, so recordings match their prompt |

---

## Part 9. Likely interview questions, with answers

**1. Walk me through your project in two minutes.**
"I built an investigator that diagnoses why a RAG app's retrieval regressed. I made a
benchmark by injecting known faults into a small RAG system, like a lowered top_k, missing
documents or a mismatched embedding model, plus controls where nothing is wrong. Then I graded
an LLM investigator against the known causes. The interesting part was evaluation. The LLM got
82% on dev, but a one-line threshold rule got 65%, and when the LLM saw only metrics it did no
better than that rule. So I added deterministic measurements, compared against a rules-only
classifier, and froze a pre-registered test split with unseen fault types before running
anything on it."

**2. Why did you build baselines? Isn't 82% good?**
"82% alone has no reference point. The controls were right by construction, and a rule
explained most of the rest. Baselines tell you what the LLM actually adds. Here it added
nothing at metrics_only, which changed what I built next."

**3. Why recall@5 and MRR, not answer accuracy?**
"Retrieval is the usual point of failure in RAG, and it can be measured exactly without an LLM
judge. Recall tells you whether the right document was found at all, and MRR tells you how high
it ranked. Answer-level evaluation would add LLM noise on top."

**4. How do you know your test results aren't overfitted?**
"I designed everything on the dev split. The test split is frozen by a hash, recorded in a
preregistration document with the success criteria, and the code refuses to run test unless
the tree is clean and at a git tag. Test also includes two fault families that never appear in
dev."

**5. What is data leakage, and where could it happen here?**
"Leakage is answer information reaching the model. Here it could come from scenario
filenames, config fields at the metrics-only level, or the reported top_k. I made ids opaque,
removed withheld fields from the data itself, and reported the baseline k instead. Leakage can
also reach the designer: I wrote L1 after seeing dev errors, which is why only test counts."

**6. Why McNemar and not a t-test or chi-square on accuracies?**
"Both systems answer the same incidents, so the results are paired. McNemar uses only the
disagreements. Unpaired tests treat the two lists as independent and give the wrong p-value."

**7. What would you do with an LLM that abstains too much?**
"First I'd check whether the prompt causes it. Ours says not to guess withheld fields, which
may push it to say inconclusive. Then I'd require ranked hypotheses even when it abstains, and
give it deterministic measurements so it reasons over facts. Each change gets a new prompt
namespace and is measured on dev."

**8. Why should the LLM output JSON instead of free text?**
"Typed output can be validated, graded automatically and never executed. The model returns a
Diagnosis object with a label from a closed list, ranked hypotheses and confidences. If it
returns invalid JSON, we ask for a repair up to twice, and if that still fails it counts as a
format failure."

**9. How do you handle the free-tier rate limits?**
"Every response is cached by a hash of the request. Replay mode re-runs the benchmark with zero
calls. There's a hard budget on live calls, backoff on rate-limit errors, a pause between calls,
and an outage aborts the run instead of being scored as a wrong answer."

**10. If rules_only beats the LLM on test, was the project a failure?**
"No. It's a finding. It would mean that for these faults, deterministic signals carry the
diagnosis, and the LLM should be used where rules don't reach: explaining, proposing
experiments, and handling unseen fault types. I pre-committed to publishing whatever the test
shows."

**11. What are the biggest weaknesses?**
"Only 28 questions and 14 documents, faults injected rather than natural, a closed list of
causes, limited statistical power on test, and an evidence format that assumes labelled eval
questions, which production doesn't have. I'd address the last one by turning verified
incidents into new labelled eval cases (ADR 006)."

**12. How would this run on Google Cloud?**
"Package it in Docker and run it on Cloud Run. Use Vertex AI for Gemini, Cloud Storage for
recordings and reports, and Cloud Logging or OpenTelemetry traces as the evidence source. The
human-approval step before a fix could be a workflow pause, for example in LangGraph."

---

## Part 10. Where things are

- Plan and state: `docs/HANDOFF.md`
- Pre-registered test plan: `docs/results/PREREGISTRATION.md`
- Decisions: `docs/decisions/`
- Replay the dev comparison yourself:
  `uv run python -m investigator.bench --repeats 1 --mode replay --cache benchmark/recorded --pause 0`
- Check the frozen test hash: `uv run python -m benchmark.freeze`
