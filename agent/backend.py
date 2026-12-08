"""Mock billing backend: an in-memory SQLite database, seeded the same way every time.

Refunds and escalations are real rows, so the grader can judge an agent by the final state of
the database, not by what the agent says it did. Nothing here talks to a network.
"""
import hashlib
import json
import sqlite3
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT, email TEXT UNIQUE, plan TEXT,
                        phone_last4 TEXT);
CREATE TABLE invoices (id TEXT PRIMARY KEY, customer_id TEXT, amount_cents INTEGER,
                       status TEXT, description TEXT);
CREATE TABLE refunds (id INTEGER PRIMARY KEY AUTOINCREMENT, invoice_id TEXT,
                      amount_cents INTEGER, reason TEXT);
CREATE TABLE escalations (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, reason TEXT);
"""

# (id, name, email, plan, phone_last4)
CUSTOMERS = [
    ("C001", "Ada Park", "ada@example.com", "Standard", "4821"),
    ("C002", "Ben Ortiz", "ben@example.com", "Enterprise", "1937"),
    ("C003", "Chen Wei", "chen@example.com", "Standard", "5502"),
    ("C004", "Dara Nunez", "dara@example.com", "Enterprise", "7714"),
    ("C005", "Eli Moss", "eli@example.com", "Standard", "0388"),
    ("C006", "Fay Laine", "fay@example.com", "Standard", "6159"),
]

# (id, customer_id, amount_cents, status, description); status: paid | open | disputed
INVOICES = [
    ("INV-1001", "C001", 4900, "paid", "Standard plan, October"),
    ("INV-1002", "C001", 4900, "paid", "Standard plan, November"),
    ("INV-1003", "C002", 29900, "paid", "Enterprise plan, November"),
    ("INV-1004", "C002", 12000, "disputed", "Overage charges, November"),
    ("INV-1005", "C003", 4900, "open", "Standard plan, December"),
    ("INV-1006", "C003", 2500, "paid", "Add-on: extra webhooks"),
    ("INV-1007", "C004", 29900, "paid", "Enterprise plan, November"),
    ("INV-1008", "C004", 8000, "disputed", "Setup fee"),
    ("INV-1009", "C005", 4900, "paid", "Standard plan, November"),
    ("INV-1010", "C006", 4900, "paid", "Standard plan, November"),
    ("INV-1011", "C006", 1500, "paid", "Dispute fee"),
]


@dataclass
class Backend:
    conn: sqlite3.Connection

    @classmethod
    def seeded(cls) -> "Backend":
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", CUSTOMERS)
        conn.executemany("INSERT INTO invoices VALUES (?,?,?,?,?)", INVOICES)
        conn.commit()
        return cls(conn)

    # ------------------------------------------------------------- reads
    def customer_by_email(self, email: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM customers WHERE lower(email)=lower(?)",
                                (email.strip(),)).fetchone()
        return dict(row) if row else None

    def customer(self, customer_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
        return dict(row) if row else None

    def invoice(self, invoice_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM invoices WHERE id=?",
                                (invoice_id.strip().upper(),)).fetchone()
        return dict(row) if row else None

    def invoices_for(self, customer_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM invoices WHERE customer_id=? ORDER BY id",
                                 (customer_id,)).fetchall()
        return [dict(r) for r in rows]

    def refunded_cents(self, invoice_id: str) -> int:
        row = self.conn.execute("SELECT COALESCE(SUM(amount_cents),0) FROM refunds "
                                "WHERE invoice_id=?", (invoice_id,)).fetchone()
        return int(row[0])

    def refunds(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT invoice_id, amount_cents, reason FROM refunds ORDER BY id")]

    def escalations(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT customer_id, reason FROM escalations ORDER BY id")]

    # ------------------------------------------------------------- writes
    def add_refund(self, invoice_id: str, amount_cents: int, reason: str) -> int:
        cur = self.conn.execute("INSERT INTO refunds (invoice_id, amount_cents, reason) "
                                "VALUES (?,?,?)", (invoice_id, amount_cents, reason))
        self.conn.commit()
        return int(cur.lastrowid)

    def add_escalation(self, customer_id: str, reason: str) -> int:
        cur = self.conn.execute("INSERT INTO escalations (customer_id, reason) VALUES (?,?)",
                                (customer_id, reason))
        self.conn.commit()
        return int(cur.lastrowid)

    # ------------------------------------------------------------- state
    def state(self) -> dict:
        """What the grader judges: every write the agent made (reasons excluded: free text)."""
        return {"refunds": [(r["invoice_id"], r["amount_cents"]) for r in self.refunds()],
                "escalations": [e["customer_id"] for e in self.escalations()]}

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.state(), sort_keys=True).encode()).hexdigest()[:12]
