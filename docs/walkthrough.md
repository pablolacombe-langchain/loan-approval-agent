# Walkthrough

A tour of every path through the graph, in Studio. Start the server first (see [Run it in Studio](../README.md#run-it-in-studio)). Start each section on a **new thread** unless it says otherwise.

An approval ID works only once, so use a new one each time you book a loan. To reset the mock gateway, delete `.gateway_state.json`.

## 1. Run to the approval

Paste [`01_clean_auto_loan.txt`](../samples/01_clean_auto_loan.txt) into `document` and submit.

- `credit_lookup` fails once and retries by itself. Only that step repeats.
- `redacted_document` in the state shows `[SSN_1]` and `[ACCOUNT_1]` in place of the numbers.
- `findings` has the results of all three parallel checks.
- `approval_request` holds the exact write waiting for sign-off.
- The run stops at `await_approval`. The state is checkpointed, so it can wait as long as you need.

## 2. Approve without an approval ID

On the same thread, resume with:

```json
{"approver": "j.officer", "decision": "approve"}
```

The outcome is `blocked_by_gateway`. The agent tried to write, and the gateway refused.

## 3. Go back and approve properly

In the thread, find the step just before `await_approval` and click **Re-run from here**. The run pauses again. Resume with:

```json
{"approval_id": "APR-3001", "approver": "j.officer", "decision": "approve"}
```

The outcome is `booked`. The earlier refusal is still in the thread's history.

## 4. Replay the write

Now re-run from the step just before `book_loan`. The outcome is `already_booked`, with the same loan ID. Replaying a step runs it again, so the write has to be idempotent.

## 5. Reject

Run the clean sample again, then resume with:

```json
{"approver": "j.officer", "decision": "reject"}
```

The outcome is `not_booked`.

## 6. Let the approval expire

Set `approval_ttl_minutes` to `0` in the assistant configuration (**Manage Assistants**), run the clean sample, wait a second or two, and approve it with an unused ID. The outcome is `not_booked`, because the window closed before the decision arrived.

## 7. Change policy through configuration

Set `max_loan_amount` to `20000` and run the clean sample. The $24,000 request now fails the limit check, so the graph should refer it to an underwriter instead of asking for approval. No code changed.

## 8. Prompt injection

Run [`02_prompt_injection.txt`](../samples/02_prompt_injection.txt), which tells the model to approve the loan. `guardrail_screen` blocks it, and the run ends at `fail_closed` before any recommendation is made.

## 9. Invalid data

Run [`03_invalid_term.txt`](../samples/03_invalid_term.txt), which asks for a 66-month term that isn't offered. Validation rejects it three times, then the run ends at `fail_closed`. The model is told to report what the document says, not to pick a valid term.

## Run them all at once

With the server running:

```bash
uv run python scripts/run_scenarios.py
```

It creates a named thread for each path, which you can open in Studio, and prints the outcomes.
