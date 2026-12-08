# 006: Turn verified incidents into regression tests

- Status: **Accepted** (2026-12-08). Decided before it is built; the regression-capture step is
  planned for Phase E of docs/AGENT_PIVOT.md.
- Related: 004 (incident definition and the 0.10 threshold), 008 (frozen, pre-registered test set).

## Context

Evaluation runs before release, but incidents still happen in production. The investigator
diagnoses an incident, and the demo already proposes a whitelisted fix, asks a human to approve
it, and verifies recovery by re-running the eval. After that, the knowledge is lost: nothing
stops the same class of failure from shipping again.

Two kinds of protection are available:

1. **Eval cases.** For the RAG app, these are new questions with gold documents. For the agent
   (v2), they are new tasks with grader expectations. They catch quality regressions but need
   correct labels.
2. **Deterministic pre-deploy checks.** Plain assertions on config, index manifests and tool
   schemas. They need no labels and no model calls, so they can run on every deploy. Examples
   that map to known faults:
   - the query embedder's id matches the embedder recorded in the index manifest (embedding_mismatch);
   - every corpus document appears in the index manifest (missing_document);
   - serving top_k is at least the approved top_k (retrieval_depth);
   - for the agent: the deployed prompt, model and tool-schema versions match the approved
     release, or the release notes list the change.

Two constraints shape the design. Production has no gold labels, so an LLM cannot be trusted to
write labels alone. And the benchmark relies on a split that must not be tuned against, so eval
sets cannot change silently.

## Decision

After a fix is **verified**, the system **proposes** regression protection. It never adds it by
itself.

1. **Typed proposals from a whitelist.** Proposals are typed data (Pydantic), never code or
   shell. Checks are chosen from a fixed list of check types with parameters, in the same spirit
   as the whitelisted fixes and the planned L3 experiment knobs.
2. **Human approval.** A human approves or rejects each proposal. For eval cases, the human
   confirms the gold label; a label is never taken from the LLM alone.
3. **Fail-then-pass rule.** A proposal is accepted only if it **fails on the faulty system and
   passes on the fixed one**, checked by running it. A test that passes on both proves nothing;
   one that fails on both is broken.
4. **Provenance.** Every addition records the incident id, date, reason and approver.
5. **Versioned eval sets.** Adding a case creates a new eval-set version, and the baseline is
   recomputed for it. Every result and scenario records the eval-set version it was measured on,
   and 004's threshold is applied against the baseline of that same version.
6. **Incident-derived cases go to the tuning side.** They were designed after seeing the
   failure, so putting them in a held-out slice would leak that knowledge into the final
   measurement. Held-out data only ever comes from a new, pre-registered test set (008).

## Consequences

Positive:
- A known failure class cannot ship again unnoticed: the pre-deploy check stops it before an
  eval run is needed.
- The eval set grows from real failures, which addresses the "28 questions is small" weakness.
- Provenance makes each test explainable.

Costs:
- Human work per incident: approving proposals and confirming labels.
- Recomputing the baseline changes what 004 compares against. A scenario that crossed the 0.10
  threshold on eval-set v1 may not on v2, so scenarios stay pinned to their eval-set version, or
  are re-validated (the loader already refuses invalid scenarios).
- With 28 questions one question moves recall by about 0.036, so metrics are not comparable
  across eval-set versions.

## Limits

- It reduces repeats of **known** failure classes, not novel ones.
- It is only as good as the human label check.

## Alternatives considered

- **Let the LLM add tests automatically.** Rejected: unverified labels, and the LLM would be
  writing to the thing that grades it.
- **Only eval cases.** Rejected: they need labels and a full run; a config assertion catches
  the same faults for free.
- **Only deterministic checks.** Rejected: they cannot catch quality regressions that leave
  config and manifests looking correct.
