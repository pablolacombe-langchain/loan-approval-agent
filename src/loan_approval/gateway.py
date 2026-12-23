"""Mock of the gateway in front of a credit bureau and a core banking system.
Synthetic data only.

The point it makes: the *gateway*, not the agent, enforces the approval.
- Read tools (credit profile) go through it with the session ID.
- The write tool (create loan) is refused without an approval ID, refuses an
  approval ID that was already used for another session (single use), and is
  idempotent per session, so a replay or a retry after a crash never books twice.

It does not check that the ID was really issued: a real gateway would look it up in
the approval service.

State lives in a small JSON file so it survives process restarts (see
scripts/durable_resume.py).
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

_STATE_FILE = Path(os.environ.get("GATEWAY_STATE_FILE", Path(__file__).resolve().parents[2] / ".gateway_state.json"))

# Synthetic credit bureau data, keyed by customer ID.
_CREDIT = {
    "CUST-100001": {"score": 751, "open_tradelines": 6, "delinquencies_24m": 0, "bankruptcies": 0},
    "CUST-100003": {"score": 648, "open_tradelines": 11, "delinquencies_24m": 2, "bankruptcies": 0},
    "CUST-100002": {"score": 704, "open_tradelines": 4, "delinquencies_24m": 0, "bankruptcies": 0},
}

# Sessions whose first credit call should "time out" once, so the retry policy is visible.
_FLAKY_SEEN: set[str] = set()


class GatewayTimeout(Exception):
    """Transient error from the gateway. The graph retries these per node."""


class GatewayRejected(Exception):
    """The gateway refused the call. Never retried: the graph fails closed."""


def _load() -> dict[str, Any]:
    if _STATE_FILE.exists():
        return json.loads(_STATE_FILE.read_text())
    return {"used_approvals": {}, "loans_by_session": {}}


def _save(state: dict[str, Any]) -> None:
    _STATE_FILE.write_text(json.dumps(state, indent=2))


@tool
def get_credit_profile(customer_id: str, session_id: str) -> dict:
    """Read-only: fetch a customer's credit profile through the gateway."""
    if session_id not in _FLAKY_SEEN:
        _FLAKY_SEEN.add(session_id)
        raise GatewayTimeout("gateway timed out after 3s (simulated, first call per session)")
    profile = _CREDIT.get(customer_id)
    if profile is None:
        return {"customer_id": customer_id, "found": False}
    return {"customer_id": customer_id, "found": True, **profile}


@tool
def core_create_loan(
    session_id: str,
    customer_id: str,
    amount: float,
    term_months: int,
    apr: float,
    approval_id: str | None = None,
    approver: str | None = None,
) -> dict:
    """Write: book the loan in the core system. Requires a valid, unused approval ID."""
    state = _load()

    # Idempotency: same session already booked -> return the existing loan, no second write.
    existing = state["loans_by_session"].get(session_id)
    if existing:
        return {**existing, "status": "already_booked", "note": "idempotent replay: no duplicate write"}

    if not approval_id:
        raise GatewayRejected("write refused: no approval ID on the call")
    used_by = state["used_approvals"].get(approval_id)
    if used_by and used_by != session_id:
        raise GatewayRejected(f"write refused: approval {approval_id} was already used by another session")

    loan = {
        "loan_id": f"LN-{uuid.uuid4().hex[:8].upper()}",
        "customer_id": customer_id,
        "amount": amount,
        "term_months": term_months,
        "apr": apr,
        "approval_id": approval_id,
        "approver": approver,
        "booked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "booked",
    }
    state["used_approvals"][approval_id] = session_id
    state["loans_by_session"][session_id] = loan
    _save(state)
    return loan
