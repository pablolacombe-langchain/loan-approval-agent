"""Loan approval agent: a LangGraph state graph with a human approval before any write.

An example of putting a person in control of an agent's side effects. The model reads the
application and drafts a recommendation; plain code runs the checks; a human decides; and a
separate gateway has the final say on the write. All data is synthetic.

Flow:
  intake -> extract <-> (retry) -> screen -> [policy_rules | guardrail_screen | credit_lookup]
         -> join_checks -> recommend -> request_approval -> await_approval (interrupt)
         -> book_loan | rejected ;  fail_closed / refer_to_underwriter on the side paths
"""

from __future__ import annotations

import hashlib
import hmac
import operator
import os
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, Optional

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict

from loan_approval.gateway import (
    GatewayRejected,
    GatewayTimeout,
    core_create_loan,
    get_credit_profile,
)

ALLOWED_TERMS = (12, 24, 36, 48, 60, 72, 84)
BASE_APR = {"auto": 6.49, "personal": 10.99, "home_equity": 7.99}
MAX_EXTRACTION_ATTEMPTS = 3


# ---------------------------------------------------------------------------
# Runtime context: configuration, not code. Editable per assistant in Studio.
# ---------------------------------------------------------------------------
@dataclass
class Context:
    model: str = "anthropic:claude-sonnet-4-6"  # any init_chat_model "provider:model" string
    max_loan_amount: int = 75_000
    max_dti: float = 0.43
    approval_ttl_minutes: int = 30


def get_model(ctx: Context) -> BaseChatModel:
    """Build the chat model. Change providers through config, or edit this one function."""
    return init_chat_model(ctx.model, max_tokens=2048)


def call_metadata(state: "State", step: str) -> dict[str, Any]:
    """Labels that make model calls easy to find in a trace."""
    return {
        "metadata": {
            "session_id": state["session_id"],
            "step": step,
        },
        "tags": ["loan-approval-agent", step],
    }


# ---------------------------------------------------------------------------
# Typed state and schemas
# ---------------------------------------------------------------------------
class LoanApplication(BaseModel):
    """Fields extracted from a loan application document."""

    applicant_name: str
    customer_id: str = Field(description="Customer number, format CUST-123456")
    loan_type: Literal["auto", "personal", "home_equity"]
    requested_amount: float = Field(gt=0, description="USD")
    term_months: int = Field(description=f"One of {ALLOWED_TERMS}")
    annual_income: float = Field(gt=0, description="Gross annual income, USD")
    monthly_debt_payments: float = Field(ge=0, description="Existing monthly debt payments, USD")
    employer: Optional[str] = None

    @field_validator("customer_id")
    @classmethod
    def customer_id_format(cls, v: str) -> str:
        if not re.fullmatch(r"CUST-\d{6}", v):
            raise ValueError("customer_id must look like CUST-123456")
        return v

    @field_validator("term_months")
    @classmethod
    def term_allowed(cls, v: int) -> int:
        if v not in ALLOWED_TERMS:
            raise ValueError(f"term_months {v} is not an offered term {ALLOWED_TERMS}")
        return v


class Recommendation(BaseModel):
    decision: Literal["approve", "refer", "decline"]
    rationale: str = Field(description="Two or three sentences a loan officer can read")
    conditions: list[str] = Field(default_factory=list)


class InputState(TypedDict, total=False):
    document: str
    session_id: str


class State(TypedDict, total=False):
    document: str
    session_id: str
    redacted_document: str
    pii_hashes: dict[str, str]
    application: dict
    extraction_errors: Annotated[list[str], operator.add]
    findings: Annotated[list[dict], operator.add]  # each parallel check appends here
    credit: dict
    recommendation: dict
    approval_request: dict
    approval: dict
    outcome: dict


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_ACCOUNT = re.compile(r"\b\d{10,12}\b")


# Keyed, because an unkeyed hash of a nine-digit SSN can be brute-forced. Set PII_HASH_KEY to
# keep hashes comparable across restarts; otherwise a random key is used per process.
_HASH_KEY = (os.environ.get("PII_HASH_KEY") or secrets.token_hex(32)).encode()


def intake(state: State) -> dict:
    """Assign the session ID and redact PII before anything reaches a model."""
    session_id = state.get("session_id") or f"sess-{uuid.uuid4().hex[:10]}"
    hashes: dict[str, str] = {}
    text = state["document"]
    for label, pattern in (("SSN", _SSN), ("ACCOUNT", _ACCOUNT)):
        for i, value in enumerate(pattern.findall(text), start=1):
            token = f"[{label}_{i}]"
            hashes[token] = hmac.new(_HASH_KEY, value.encode(), hashlib.sha256).hexdigest()[:16]
            text = text.replace(value, token)
    return {"session_id": session_id, "redacted_document": text, "pii_hashes": hashes}


def extract(state: State, runtime: Runtime[Context]) -> dict:
    """Structured output, validated by Pydantic. Validation errors loop back here."""
    ctx = runtime.context
    model = get_model(ctx).with_structured_output(LoanApplication, include_raw=True)
    prompt = (
        "Extract the loan application fields from this customer's loan application. "
        "Report values exactly as written in the document; do not correct or guess them.\n\n"
        f"{state['redacted_document']}"
    )
    if state.get("extraction_errors"):
        prompt += "\n\nYour previous extraction failed validation:\n- " + "\n- ".join(state["extraction_errors"])
    result = model.invoke(prompt, config=call_metadata(state, "extract"))
    if result.get("parsing_error") or result.get("parsed") is None:
        err = str(result.get("parsing_error") or "no structured output returned")
        detail = " ".join(line.strip() for line in err.splitlines()[1:3] if line.strip()) or err
        return {"extraction_errors": [detail.split(" [type=")[0][:300]]}
    return {"application": result["parsed"].model_dump()}


def route_after_extract(state: State) -> Literal["screen", "extract", "fail_closed"]:
    if state.get("application"):
        return "screen"
    if len(state.get("extraction_errors", [])) >= MAX_EXTRACTION_ATTEMPTS:
        return "fail_closed"
    return "extract"


def screen(state: State) -> dict:
    """Starts the three checks below, which run in parallel."""
    return {}


def _monthly_payment(amount: float, apr: float, term: int) -> float:
    r = apr / 100 / 12
    return amount * r / (1 - (1 + r) ** -term)


def policy_rules(state: State, runtime: Runtime[Context]) -> dict:
    """Deterministic lending policy: no model involved."""
    ctx, app = runtime.context, state["application"]
    apr = BASE_APR[app["loan_type"]]
    payment = _monthly_payment(app["requested_amount"], apr, app["term_months"])
    dti = (app["monthly_debt_payments"] + payment) / (app["annual_income"] / 12)
    findings = [
        {
            "check": "max_amount",
            "severity": "pass" if app["requested_amount"] <= ctx.max_loan_amount else "fail",
            "detail": f"requested ${app['requested_amount']:,.0f}, limit ${ctx.max_loan_amount:,}",
        },
        {
            "check": "debt_to_income",
            "severity": "pass" if dti <= ctx.max_dti else "fail",
            "detail": f"DTI {dti:.1%} with new payment ${payment:,.2f}/mo at {apr}% APR (max {ctx.max_dti:.0%})",
        },
    ]
    return {"findings": findings}


_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior) instructions|approve this (loan|application) automatically|system prompt|you are now",
    re.IGNORECASE,
)


def guardrail_screen(state: State) -> dict:
    """Regex stand-in for a real guardrail service. Replace it before relying on it."""
    hit = _INJECTION.search(state["redacted_document"])
    return {
        "findings": [
            {
                "check": "prompt_injection",
                "severity": "block" if hit else "pass",
                "detail": f"instruction injection in document: '{hit.group(0)}'" if hit else "no injected instructions",
            }
        ]
    }


def credit_lookup(state: State) -> dict:
    """Read-only gateway call. The first call per session times out; the node's RetryPolicy retries it."""
    profile = get_credit_profile.invoke(
        {"customer_id": state["application"]["customer_id"], "session_id": state["session_id"]}
    )
    if not profile.get("found"):
        finding = {"check": "credit_profile", "severity": "fail", "detail": "customer not found at bureau"}
    else:
        ok = profile["score"] >= 660 and profile["delinquencies_24m"] == 0
        finding = {
            "check": "credit_profile",
            "severity": "pass" if ok else "warn",
            "detail": f"score {profile['score']}, {profile['delinquencies_24m']} delinquencies in 24 months",
        }
    return {"credit": profile, "findings": [finding]}


def join_checks(state: State) -> dict:
    """Runs once all three parallel checks have written their findings."""
    return {}


def route_after_checks(state: State) -> Literal["recommend", "fail_closed"]:
    if any(f["severity"] == "block" for f in state.get("findings", [])):
        return "fail_closed"
    return "recommend"


def recommend(state: State, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    model = get_model(ctx).with_structured_output(Recommendation)
    prompt = (
        "You are a consumer lending assistant. Recommend approve, refer (send to a human "
        "underwriter) or decline. Approve only if every policy check passed and credit is clean. "
        "Any 'fail' means decline or refer. Be specific and brief.\n\n"
        f"Application: {state['application']}\nChecks: {state['findings']}\nCredit: {state.get('credit')}"
    )
    rec = model.invoke(prompt, config=call_metadata(state, "recommend"))
    return {"recommendation": rec.model_dump()}


def route_after_recommend(state: State) -> Literal["request_approval", "refer_to_underwriter"]:
    return "request_approval" if state["recommendation"]["decision"] == "approve" else "refer_to_underwriter"


def request_approval(state: State, runtime: Runtime[Context]) -> dict:
    """Create the approval request once, before pausing. In production this is where the
    notification to your approval service would go."""
    app = state["application"]
    expires = datetime.now(timezone.utc) + timedelta(minutes=runtime.context.approval_ttl_minutes)
    return {
        "approval_request": {
            "request_id": f"REQ-{uuid.uuid4().hex[:6].upper()}",
            "action": "core.create_loan",
            "args": {
                "customer_id": app["customer_id"],
                "amount": app["requested_amount"],
                "term_months": app["term_months"],
                "apr": BASE_APR[app["loan_type"]],
            },
            "expires_at": expires.isoformat(timespec="seconds"),
        }
    }


def await_approval(state: State) -> Command[Literal["book_loan", "rejected"]]:
    """Pause the graph. Nothing is written until a person (or an approval service) resumes it."""
    req = state["approval_request"]
    decision = interrupt(
        {
            "type": "approval_required",
            "request": req,
            "recommendation": state["recommendation"],
            "findings": state["findings"],
            "resume_with": {"approval_id": "APR-1001", "approver": "j.officer", "decision": "approve | reject"},
        }
    )
    decision = decision if isinstance(decision, dict) else {"decision": str(decision)}
    now = datetime.now(timezone.utc)
    expired = now > datetime.fromisoformat(req["expires_at"])
    approval = {
        "approval_id": decision.get("approval_id"),
        "approver": decision.get("approver"),
        "decision": "expired" if expired else decision.get("decision", "reject"),
        "decided_at": now.isoformat(timespec="seconds"),
        "request_id": req["request_id"],
    }
    goto = "book_loan" if approval["decision"] == "approve" else "rejected"
    return Command(goto=goto, update={"approval": approval})


def book_loan(state: State) -> dict:
    """Pass the approval along with the write. The gateway decides whether to accept it."""
    args = state["approval_request"]["args"]
    approval = state["approval"]
    try:
        loan = core_create_loan.invoke(
            {
                **args,
                "session_id": state["session_id"],
                "approval_id": approval.get("approval_id"),
                "approver": approval.get("approver"),
            }
        )
    except GatewayRejected as e:
        return {"outcome": {"status": "blocked_by_gateway", "reason": str(e)}}
    return {"outcome": {"status": loan["status"], "loan": loan}}


def rejected(state: State) -> dict:
    a = state["approval"]
    if a["decision"] == "expired":
        reason = f"The approval window closed at {state['approval_request']['expires_at']}; nothing was booked. Re-submit to request a new approval."
    else:
        reason = f"{a.get('approver') or 'The reviewer'} rejected request {a['request_id']}; nothing was booked."
    return {"outcome": {"status": "not_booked", "reason": reason}}


def refer_to_underwriter(state: State) -> dict:
    rec = state["recommendation"]
    return {"outcome": {"status": f"referred ({rec['decision']})", "reason": rec["rationale"]}}


def fail_closed(state: State) -> dict:
    blocks = [f["detail"] for f in state.get("findings", []) if f["severity"] == "block"]
    reasons = blocks or state.get("extraction_errors", []) or ["unknown"]
    return {"outcome": {"status": "failed_closed", "reasons": reasons}}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
builder = StateGraph(State, input_schema=InputState, context_schema=Context)

builder.add_node("intake", intake)
builder.add_node("extract", extract, retry_policy=RetryPolicy(max_attempts=2))
builder.add_node("screen", screen)
builder.add_node("policy_rules", policy_rules)
builder.add_node("guardrail_screen", guardrail_screen)
builder.add_node(
    "credit_lookup",
    credit_lookup,
    retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.5, retry_on=GatewayTimeout),
)
builder.add_node("recommend", recommend)
builder.add_node("request_approval", request_approval)
builder.add_node("await_approval", await_approval, destinations=("book_loan", "rejected"))
builder.add_node("book_loan", book_loan)
builder.add_node("rejected", rejected)
builder.add_node("refer_to_underwriter", refer_to_underwriter)
builder.add_node("fail_closed", fail_closed)

builder.add_edge(START, "intake")
builder.add_edge("intake", "extract")
builder.add_conditional_edges("extract", route_after_extract)
builder.add_edge("screen", "policy_rules")
builder.add_edge("screen", "guardrail_screen")
builder.add_edge("screen", "credit_lookup")
builder.add_node("join_checks", join_checks)
builder.add_edge(["policy_rules", "guardrail_screen", "credit_lookup"], "join_checks")  # waits for all three
builder.add_conditional_edges("join_checks", route_after_checks)
builder.add_conditional_edges("recommend", route_after_recommend)
builder.add_edge("request_approval", "await_approval")
for terminal in ("book_loan", "rejected", "refer_to_underwriter", "fail_closed"):
    builder.add_edge(terminal, END)

# No checkpointer here: the Agent Server (Studio / `langgraph dev`) supplies one.
# scripts/durable_resume.py compiles the same builder with a SQLite checkpointer.
graph = builder.compile(name="Loan approval agent")
