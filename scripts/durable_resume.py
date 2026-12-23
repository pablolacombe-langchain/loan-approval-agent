"""Durable execution without Studio: pause at the approval, exit, resume in a new process.

    uv run python scripts/durable_resume.py start            # runs to the interrupt, then exits
    uv run python scripts/durable_resume.py resume APR-1001  # new process resumes from the checkpoint
    uv run python scripts/durable_resume.py history          # checkpoint history (time travel, read-only)

SQLite keeps the example self-contained; use PostgresSaver or similar in production.
"""

import json
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from loan_approval.graph import Context, builder

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
THREAD = {"configurable": {"thread_id": "sess-durable-example"}}

conn = sqlite3.connect(ROOT / "checkpoints.sqlite", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(conn))
ctx = Context()

cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
if cmd == "start":
    doc = (ROOT / "samples/01_clean_auto_loan.txt").read_text()
    for chunk in graph.stream({"document": doc, "session_id": "sess-durable-example"}, THREAD, context=ctx, stream_mode="updates"):
        print(json.dumps(chunk, default=str)[:300])
    print("\nPaused. Next:", graph.get_state(THREAD).next, "-- process exits now.")
elif cmd == "resume":
    approval_id = sys.argv[2] if len(sys.argv) > 2 else None
    payload = {"approval_id": approval_id, "approver": "j.officer", "decision": "approve"}
    result = graph.invoke(Command(resume=payload), THREAD, context=ctx)
    print(json.dumps(result.get("outcome"), indent=2))
elif cmd == "history":
    for snap in graph.get_state_history(THREAD):
        print(snap.config["configurable"]["checkpoint_id"][:13], "step", snap.metadata.get("step"), "next", snap.next)
