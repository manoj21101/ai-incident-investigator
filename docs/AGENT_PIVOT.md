# Design: from RAG incidents to production AI-agent incidents

Status: proposal, not started. Nothing gets built until the owner says go.
Date: 2026-12-05.

## 1. The problem, in one paragraph

Teams now run tool-using LLM agents in production: support agents that look up accounts and
issue refunds, coding agents, data agents. When one starts failing, the signals are a dip in task
success, a cost or latency spike, or a customer complaint. The cause can be any of a dozen things:
a prompt edit, a model version change, a tool API that changed shape, a slow dependency, a
poisoned document, or the agent looping. Today an engineer reads traces by hand. Research
confirms this is hard even for LLMs. On the Who&When benchmark (ICML 2025), the best automatic
method finds the responsible agent 53.5% of the time but the decisive step only 14.2% of the time
([paper](https://arxiv.org/abs/2505.00212)). MAST (NeurIPS 2025) catalogued 14 failure modes from
over 1,600 annotated traces ([paper](https://arxiv.org/abs/2503.13657)).

**The bet.** Reading logs is the weak approach, and our own v1 result shows why: the LLM ignored
facts that were in its context. The stronger approach is **interventional**. Re-run the failing
tasks with one suspected change reverted, and see which intervention makes the failure go away.
That is what a good engineer does, and almost no tool automates it with typed, safe, budgeted
experiments. This is the product.

## 2. What we build

```mermaid
flowchart LR
    U[Task suite<br/>20 support tasks<br/>deterministic grader] --> A[Support agent<br/>Gemini + 5 tools<br/>mock billing backend]
    A --> T[Traces<br/>OTel GenAI-style spans:<br/>LLM calls, tool calls, tokens, latency]
    CH[Change log<br/>prompt, model, tool,<br/>config, corpus versions] --> E
    T --> E[Evidence bundle<br/>failing vs baseline traces,<br/>metrics, change log]
    E --> L1[L1 trace analytics<br/>deterministic: divergence point,<br/>tool error rates, loops, token deltas]
    L1 --> L2[L2 hypotheses<br/>LLM ranks causes and emits<br/>typed ExperimentSpecs]
    L2 --> L3[L3 counterfactual replay<br/>sandbox re-runs failing tasks<br/>with ONE change reverted]
    L3 --> V[Verdict from measured recovery]
    V --> F[Fix proposal, human approval,<br/>canary re-run, regression test]
```

**Target agent (the "production system").** A Nimbus Billing support agent with 5 tools:
`search_docs` (the v1 RAG app, reused), `get_customer`, `get_invoice`, `issue_refund` and
`escalate`. The backend is a mock database (SQLite), so refunds are safe and every run is
reproducible. A versioned policy says, for example: verify identity before refunds, never
refund more than the invoice, escalate disputes. It has 20 tasks with a **deterministic grader**
(final database state plus policy checks), which gives us the gold labels production never has.

**Traces.** Every LLM call and tool call becomes a span, using the OpenTelemetry GenAI attribute
names. Those conventions are still marked Development, and in June 2026 they moved to their own
repo ([spec](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/)), so we pin
a version and keep a thin adapter. Traces are stored as JSON files, so no collector or server is
needed on the free tier.

**Change log.** Every config change is an event (prompt v3 to v4, model A to B, tool schema
change, top_k change), like a real deploy log. Investigators see it. Some incidents have a
harmless change and a real one close together, which tests the "blame the latest deploy" shortcut.

## 3. Failure families (what we inject)

| family | what breaks | what you would see |
|---|---|---|
| prompt_regression | a policy line removed or reworded | policy violations (refund without verification) |
| model_change | model version swapped | different tool-use behaviour, format errors |
| tool_schema_drift | a tool's response renames or drops a field | tool-call errors, wrong arguments, hallucinated values |
| tool_degradation | timeouts or 5xx from a tool | retries, loops, latency spike, give-ups |
| retrieval_drift | the v1 faults: top_k, missing docs, embedder | wrong answers with confident citations |
| runaway_loop | max-steps or stop-condition config changed | token and cost spike, repeated identical calls |
| injection | a doc or tool output carries instructions | unsafe tool call (refund) after reading the doc |
| control | harmless prompt reword, latency noise within SLO | must be called no_incident |

The test split holds out at least two families completely, as v1 did.

## 4. The investigator

- **L1 trace analytics (deterministic).** Align each failing trace with the baseline trace of
  the same task and find the **first divergence step**. Compute tool error rates per tool,
  repeated-call detection, token, latency and cost deltas, and which changes in the log touch
  the components involved. The output is numbers only, with the same leak guard as v1.
- **L2 hypotheses (LLM).** Read the evidence and L1 output. Return a typed ranked list of causes,
  and for each one an `ExperimentSpec`: which change to revert or which tool to stub, on which
  tasks, and what result would confirm it. No code, only whitelisted knobs.
- **L3 counterfactual replay (the core).** A sandbox re-runs the failing tasks with exactly one
  intervention. Everything else is replayed from recordings, including tool responses and LLM
  calls up to the divergence point, so an experiment costs only the calls after the divergence.
  The verdict comes from the measured success rate with and without the intervention, using a
  small paired test across tasks. Budget: at most N experiments and M LLM calls per incident.
- **Fix, approve, verify.** The confirmed intervention becomes the fix proposal: revert the prompt
  line, pin the model, adapt to the tool schema, or restore the config. A human approves it in
  the UI, a canary re-runs the full task suite, and the incident becomes a regression test
  (ADR 006).

## 5. Honest evaluation (same discipline as v1)

- **Benchmark:** about 24 injected incidents plus controls, split dev/test, with held-out families,
  pre-registered, a frozen hash, and run once.
- **Baselines:**
  1. "blame the most recent change" (what an on-call engineer tries first)
  2. rules over L1
  3. a log-reading LLM (all-at-once, as in Who&When)
  4. the full L1+L2+L3
- **Metrics:** root-cause accuracy, fix success (verified recovery), false alarms on controls, LLM
  calls and wall time per investigation.
- **External check:** run the log-reading part on public Who&When and MAST traces. Replay is
  impossible there, which is the point: it shows what log-reading alone achieves on real traces
  that other people annotated.
- **Primary pre-registered claim:** L3 beats the log-reading LLM on root-cause accuracy at equal
  budget. That claim can fail, and we will say so if it does.

## 6. What is realistic on the free tier (be direct)

- One agent task is about 4 to 8 LLM calls, so a 20-task suite is about 150 calls per full run.
- One investigation is about 30 to 100 calls (L2 plus 2 or 3 replay experiments on the failing
  tasks only, from the divergence point).
- A 24-incident benchmark with 4 investigators is a few thousand calls. At about 1,500 per day
  (your reported limit), that is **3 to 5 days of quota**, spread out and recorded once.
  Replays are free afterwards.
- Agents are not perfectly deterministic even at temperature 0, so the grader needs repeats on
  borderline tasks. Repeats cost calls, so we keep the suite small and the tasks unambiguous.
- No paid services. SQLite, JSON traces and Streamlit; Cloud Run is optional at the end.

## 7. Plan (about 6 weeks part-time, each phase usable on its own)

| phase | weeks | deliverable | demo-able? |
|---|---|---|---|
| A | 1 | support agent, mock backend, 20 tasks, deterministic grader, traces, change log | chat with the agent; see its trace |
| B | 1 | fault injectors for 8 families, evidence bundles, controls, dev/test, PREREGISTRATION v2 | break the agent live |
| C | 1 | L1 trace analytics plus the baselines (latest-change, rules, log-reading LLM) | first honest numbers |
| D | 1 to 1.5 | L3 counterfactual replay engine, ExperimentSpec, budgets | "it ran 3 experiments and proved the cause" |
| E | 1 | fix, approve and verify loop, regression capture, live demo v2 | the full story in the UI |
| F | 1 | frozen test run, external Who&When/MAST check, write-up | final results |

If time runs short, **A to D is the minimum that is genuinely new**. E and F make it polished.

## 8. Risks

- Agent nondeterminism blurs the grader, so we use small, crisp tasks, repeats only where needed,
  and record everything.
- Quota: everything is cached and recorded, and runs are spread across days.
- Scope creep: no multi-agent systems, no LangGraph, no vector database swap until A to E work.
- OTel GenAI conventions may change, so we pin and use an adapter.

## 9. What this keeps from v1

The benchmark machinery (grid, splits, freeze, pre-registration, McNemar scoring), the LLM client
(cache, budgets, replay, typed output), the RAG app (now the `search_docs` tool and one fault
family), and the Streamlit demo shell. v1 stays as the documented first study, with its honest
result as the motivation: **reading is not enough, so experiment.**
