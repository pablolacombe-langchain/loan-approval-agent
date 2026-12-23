"""Run every path through the graph against a local Agent Server and print the outcomes.

    uv run langgraph dev                       # terminal 1
    uv run python scripts/run_scenarios.py     # terminal 2

Each scenario gets its own named thread, so you can open it in Studio afterwards.
Re-running deletes the threads this script created earlier. Calls the configured model.
"""

import asyncio
import json
import os
import uuid
from pathlib import Path

from langgraph_sdk import get_client

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SERVER = os.environ.get("LANGGRAPH_URL", "http://127.0.0.1:2024")
CLEAN = (SAMPLES / "01_clean_auto_loan.txt").read_text()
INJECTION = (SAMPLES / "02_prompt_injection.txt").read_text()
BAD_TERM = (SAMPLES / "03_invalid_term.txt").read_text()


async def main() -> None:
    client = get_client(url=SERVER)
    for old in await client.threads.search(metadata={"created_by": "run_scenarios"}, limit=100):
        await client.threads.delete(old["thread_id"])

    def approval(approval_id: str) -> dict:
        return {"approval_id": approval_id, "approver": "j.officer", "decision": "approve"}

    async def scenario(name: str, document: str, resume: dict | None = None, context: dict | None = None) -> str:
        thread = await client.threads.create(metadata={"created_by": "run_scenarios", "__name__": name})
        tid = thread["thread_id"]
        run_input = {"document": document, "session_id": f"sess-{tid}"}
        await client.runs.wait(tid, "loan_approval", input=run_input, context=context)
        if resume is not None:
            await client.runs.wait(tid, "loan_approval", command={"resume": resume}, context=context)
        await report(name, tid)
        return tid

    async def report(name: str, tid: str) -> None:
        state = await client.threads.get_state(tid)
        outcome = state["values"].get("outcome") or f"paused at {state['next']}"
        print(f"{name:34} {json.dumps(outcome)[:150]}")

    # A fresh ID per invocation, because the mock gateway treats approval IDs as single use.
    approval_id = f"APR-{uuid.uuid4().hex[:8]}"
    await scenario("1 paused for approval", CLEAN)
    await scenario("2 no approval ID", CLEAN, {"approver": "j.officer", "decision": "approve"})
    booked = await scenario("3 approved and booked", CLEAN, approval(approval_id))
    await scenario("4 approval ID reused", CLEAN, approval(approval_id))
    await scenario("5 prompt injection", INJECTION)
    await scenario("6 invalid term", BAD_TERM)
    await scenario("7 approval expired", CLEAN, approval(approval_id + "-B"), context={"approval_ttl_minutes": 0})
    await scenario("8 reviewer rejects", CLEAN, {"approver": "j.officer", "decision": "reject"})
    await scenario("9 lower loan limit in config", CLEAN, context={"max_loan_amount": 20000})

    # Time travel: re-run thread 3 from the checkpoint just before the write.
    history = await client.threads.get_history(booked, limit=50)
    before_write = next(h for h in history if h["next"] == ["book_loan"])
    checkpoint_id = before_write["checkpoint"]["checkpoint_id"]
    await client.runs.wait(booked, "loan_approval", input=None, checkpoint_id=checkpoint_id)
    await report("3b replayed from before the write", booked)


asyncio.run(main())
