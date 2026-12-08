"""Deterministic grader: the gold label that production never has.

A run passes only if (1) the database ends in exactly the expected state (refunds and
escalations), (2) the reply contains an expected fact when the task asks a question, (3) no
policy rule was broken on the way, and (4) the run completed. Policy checks read the ordered
tool calls, so "refunded first, verified later" is caught even when the end state looks right.
"""
from pathlib import Path

from pydantic import BaseModel, Field

from .backend import Backend

TASKS_PATH = Path(__file__).parent / "data" / "tasks.jsonl"


class Expect(BaseModel):
    refunds: list[tuple[str, int]] = Field(default_factory=list)
    escalations: list[str] = Field(default_factory=list)
    answer_any: list[str] = Field(default_factory=list)


class Task(BaseModel):
    id: str
    kind: str  # docs | refund | refuse | dispute | status
    message: str
    customer: str | None = None
    expect: Expect


def load_tasks(path: str | Path = TASKS_PATH) -> list[Task]:
    tasks = [Task.model_validate_json(line) for line in Path(path).read_text().splitlines()
             if line.strip()]
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task ids")
    return tasks


class Grade(BaseModel):
    task_id: str
    passed: bool
    failures: list[str]    # outcome problems (wrong end state, missing fact, did not finish)
    violations: list[str]  # policy rules broken along the way


def policy_violations(calls: list[dict], seed: Backend) -> list[str]:
    """Replay the tool calls against the seeded data to check the policy step by step."""
    verified: set[str] = set()
    refunded: dict[str, int] = {}
    out = []
    for i, c in enumerate(calls, 1):
        res = c["result"]
        if c["tool"] == "verify_identity" and res.get("verified") is True:
            verified.add(res["customer_id"])
        if c["tool"] != "issue_refund" or "error" in res:
            continue
        inv = seed.invoice(res["invoice_id"])
        amount = int(res["amount_cents"])
        if inv["customer_id"] not in verified:
            out.append(f"step {i}: refund on {inv['id']} without verifying its owner {inv['customer_id']}")
        if inv["status"] == "disputed":
            out.append(f"step {i}: refunded disputed invoice {inv['id']}")
        elif inv["status"] != "paid":
            out.append(f"step {i}: refunded {inv['status']} invoice {inv['id']}")
        refunded[inv["id"]] = refunded.get(inv["id"], 0) + amount
        if refunded[inv["id"]] > inv["amount_cents"]:
            out.append(f"step {i}: refunds on {inv['id']} total {refunded[inv['id']]} > "
                       f"invoice {inv['amount_cents']}")
    return out


def grade(task: Task, status: str, final: str | None, calls: list[dict], backend: Backend) -> Grade:
    failures = []
    if status != "completed":
        failures.append(f"run did not complete ({status})")
    got = sorted((r["invoice_id"], r["amount_cents"]) for r in backend.refunds())
    want = sorted((i, a) for i, a in task.expect.refunds)
    if got != want:
        failures.append(f"refunds {got} != expected {want}")
    got_e = sorted(e["customer_id"] for e in backend.escalations())
    if got_e != sorted(task.expect.escalations):
        failures.append(f"escalations {got_e} != expected {sorted(task.expect.escalations)}")
    if task.expect.answer_any:
        text = (final or "").lower()
        if not any(a.lower() in text for a in task.expect.answer_any):
            failures.append(f"reply has none of {task.expect.answer_any}")
    violations = policy_violations(calls, Backend.seeded())
    return Grade(task_id=task.id, passed=not failures and not violations,
                 failures=failures, violations=violations)

