"""Graph tests with a fake model: no API key or network needed."""

import re
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from loan_approval import gateway
from loan_approval import graph as g

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
APPROVE = {"approval_id": "APR-1", "approver": "j.officer", "decision": "approve"}


class FakeModel:
    """Reads fields with regexes and approves when no check failed. Records its prompts."""

    def __init__(self, prompts):
        self.prompts = prompts

    def with_structured_output(self, schema, include_raw=False):
        self.schema = schema
        return self

    def invoke(self, prompt, config=None):
        self.prompts.append(prompt)
        if self.schema is g.Recommendation:
            bad = "'severity': 'fail'" in prompt
            return g.Recommendation(decision="refer" if bad else "approve", rationale="test")

        def field(label):
            return re.search(rf"{label}: \$?([^\n(]+)", prompt).group(1).strip()

        def number(label):
            return float(field(label).split()[0].replace(",", ""))

        try:
            parsed = g.LoanApplication(
                applicant_name=field("Applicant"),
                customer_id=field("Customer number"),
                loan_type=field("Loan type").lower().replace(" ", "_"),
                requested_amount=number("Amount requested"),
                term_months=int(number("Term")),
                annual_income=number("Gross annual income"),
                monthly_debt_payments=number("Current monthly debt payments"),
            )
            return {"parsed": parsed, "parsing_error": None}
        except ValueError as e:
            return {"parsed": None, "parsing_error": e}


@pytest.fixture
def prompts(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(g, "get_model", lambda ctx: FakeModel(seen))
    monkeypatch.setattr(gateway, "_STATE_FILE", tmp_path / "gateway.json")
    gateway._FLAKY_SEEN.clear()
    return seen


@pytest.fixture
def app(prompts):
    return g.builder.compile(checkpointer=InMemorySaver())


def start(app, sample="01_clean_auto_loan.txt", session="s1", **ctx):
    cfg = {"configurable": {"thread_id": session}}
    context = g.Context(**ctx)
    doc = (SAMPLES / sample).read_text()
    state = app.invoke({"document": doc, "session_id": session}, cfg, context=context)
    return state, lambda resume: app.invoke(Command(resume=resume), cfg, context=context)["outcome"]


def test_pauses_before_write_then_books(app):
    state, resume = start(app)
    assert "__interrupt__" in state and "outcome" not in state
    assert not gateway._STATE_FILE.exists()
    outcome = resume(APPROVE)
    assert outcome["status"] == "booked"
    assert outcome["loan"]["approval_id"] == "APR-1"


def test_model_never_sees_raw_pii(app, prompts):
    state, _ = start(app)
    assert set(state["pii_hashes"]) == {"[SSN_1]", "[ACCOUNT_1]"}
    assert prompts and not any("900-12-0001" in p or "000000123456" in p for p in prompts)


def test_write_without_approval_id_is_refused(app):
    _, resume = start(app)
    assert resume({"approver": "j.officer", "decision": "approve"})["status"] == "blocked_by_gateway"


def test_approval_id_is_single_use(app):
    start(app, session="s1")[1](APPROVE)
    assert start(app, session="s2")[1](APPROVE)["status"] == "blocked_by_gateway"


def test_replaying_the_write_does_not_book_twice(app):
    _, resume = start(app)
    loan_id = resume(APPROVE)["loan"]["loan_id"]
    cfg = {"configurable": {"thread_id": "s1"}}
    before_write = next(s for s in app.get_state_history(cfg) if s.next == ("book_loan",))
    outcome = app.invoke(None, before_write.config, context=g.Context())["outcome"]
    assert outcome["status"] == "already_booked" and outcome["loan"]["loan_id"] == loan_id


@pytest.mark.parametrize("resume_with, ttl", [({"decision": "reject"}, 30), (APPROVE, -1)])
def test_rejected_or_expired_is_not_booked(app, resume_with, ttl):
    _, resume = start(app, approval_ttl_minutes=ttl)
    assert resume(resume_with)["status"] == "not_booked"


def test_injection_fails_closed_before_recommendation(app):
    state, _ = start(app, "02_prompt_injection.txt")
    assert state["outcome"]["status"] == "failed_closed" and "recommendation" not in state


def test_invalid_term_retries_then_fails_closed(app):
    state, _ = start(app, "03_invalid_term.txt")
    assert state["outcome"]["status"] == "failed_closed"
    assert len(state["extraction_errors"]) == g.MAX_EXTRACTION_ATTEMPTS


def test_loan_limit_comes_from_config(app):
    state, _ = start(app, max_loan_amount=20_000)
    assert state["outcome"]["status"] == "referred (refer)"
