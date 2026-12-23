# Loan approval agent

A reference [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) agent that reviews a loan application, then **pauses for a human approval before it writes anything**.

Use it as a starting point for any workflow where an LLM does part of the work but a person has to sign off on the action: lending, claims, refunds, procurement, access requests. The loan scenario is only the example.

> [!IMPORTANT]
> This is a teaching example, not lending software. All applicants, account numbers and credit data are made up, the credit bureau and core banking system are mocks, and the policy limits and rates are placeholders. Don't put real customer data through it. See [Limitations](#limitations).

## What it demonstrates

| Pattern | Where to look |
|---|---|
| Branching, with a retry loop for bad model output | `State`, `extract`, `route_after_extract` |
| Parallel checks that join before the next step | `screen` → three checks → `join_checks` |
| Automatic retry of one flaky step | `RetryPolicy` on `credit_lookup` |
| Pause for a human, resume hours or days later | `interrupt()` in `await_approval` |
| Approval enforced outside the agent | `core_create_loan` in `gateway.py` |
| Writes that are safe to replay | Idempotency check in `core_create_loan` |
| PII redaction before any model call | `intake` |
| Validated structured output that fails closed | `LoanApplication`, `fail_closed` |
| Model and policy limits as configuration | `Context` |

## How it works

```mermaid
flowchart TD
    START([start]) --> intake
    intake --> extract
    extract -. "invalid, try again (max 3)" .-> extract
    extract -. valid .-> screen
    extract -. "still invalid" .-> fail_closed
    screen --> policy_rules
    screen --> guardrail_screen
    screen --> credit_lookup
    policy_rules --> join_checks
    guardrail_screen --> join_checks
    credit_lookup --> join_checks
    join_checks -. "a check blocks" .-> fail_closed
    join_checks -. ok .-> recommend
    recommend -. approve .-> request_approval
    recommend -. "refer or decline" .-> refer_to_underwriter
    request_approval --> await_approval{{"await_approval (pauses)"}}
    await_approval -. approved .-> book_loan
    await_approval -. "rejected or expired" .-> rejected
```

| Node | What it does | Calls a model? |
|---|---|---|
| `intake` | Assigns a session ID and replaces SSNs and account numbers with tokens | No |
| `extract` | Turns the application text into a validated `LoanApplication`; validation errors are fed back for another try | Yes |
| `screen` | Starts the three checks in parallel | No |
| `policy_rules` | Checks the loan limit and debt-to-income ratio in plain code | No |
| `guardrail_screen` | Looks for prompt injection in the application text | No |
| `credit_lookup` | Reads the credit profile through the gateway; the first call per session times out on purpose, to show the retry | No |
| `join_checks` | Waits for all three checks | No |
| `recommend` | Recommends approve, refer or decline, with a rationale | Yes |
| `request_approval` | Records the exact write to approve and when the request expires | No |
| `await_approval` | Pauses the graph until someone resumes it with a decision | No |
| `book_loan` | Sends the write and the approval record to the gateway | No |
| `rejected`, `refer_to_underwriter`, `fail_closed` | End the run with a reason and no write | No |

**The main design choice:** the agent never decides whether it is allowed to write. It passes the approval to the gateway, and the gateway refuses the write if the approval ID is missing or was already used. A bug or a manipulated prompt in the agent can't skip that check.

## Quick start

You need:

- Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/)
- An Anthropic API key, or [another provider](#configuration)
- For Studio, a free [LangSmith](https://smith.langchain.com) account and a Chromium-based browser or Firefox

```bash
git clone https://github.com/pablolacombe-langchain/loan-approval-agent.git
cd loan-approval-agent
cp .env.example .env      # then add your ANTHROPIC_API_KEY
uv sync
```

Then run it [in Studio](#run-it-in-studio) or [from the terminal](#without-studio).

## Run it in Studio

Studio is a visual debugger for LangGraph. The page is hosted, but it connects to the server on your machine, where the graph runs.

**1. Start the server** and leave it running:

```bash
uv run langgraph dev
```

Studio opens in your browser. If it doesn't, sign in to LangSmith and go to:

```
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

**2. Submit an application.** In the **Input** section, paste the contents of [`samples/01_clean_auto_loan.txt`](samples/01_clean_auto_loan.txt) into `document`. Leave `session_id` empty and click **Submit**.

If you switch the input to raw JSON, the document has to be a single string with `\n` for line breaks. This prints it ready to paste:

```bash
uv run python -c "import json; print(json.dumps({'document': open('samples/01_clean_auto_loan.txt').read()}))"
```

**3. Watch it pause.** The nodes light up as they run, and the run stops at `await_approval`. Expand the steps to see the redacted text, the results of the three checks and the write waiting for approval. Nothing has been written yet.

**4. Approve it.** Enter this as the resume value and resume the run:

```json
{"approval_id": "APR-1001", "approver": "j.officer", "decision": "approve"}
```

The run ends with the outcome `booked`, and the loan record carries the approval ID and approver.

**5. Try more.**

| To | Do this |
|---|---|
| Start over | Click **+ New Thread**. Use a new approval ID each time, because each one works once. |
| Go back in time | Click **Re-run from here** on an earlier step in the thread. |
| Change the model or limits | Click **Manage Assistants** and edit the [configuration](#configuration). |

The [walkthrough](docs/walkthrough.md) covers every other path: refused writes, rejection, expiry, time travel, prompt injection and invalid data.

### If something goes wrong

| Problem | Fix |
|---|---|
| "Failed to load assistants", or Studio can't connect | Check that the server is still running. Safari and Brave Shields block connections to `localhost`: use another browser, turn Shields off for the page, or start the server with `uv run langgraph dev --tunnel`. The tunnel gives your local server a public URL while it runs. See [Studio troubleshooting](https://docs.langchain.com/langsmith/troubleshooting-studio). |
| Port 2024 is in use | Run `uv run langgraph dev --port 2025` and change the port in the Studio URL. |
| The run fails at `extract` with an authentication error | Check `ANTHROPIC_API_KEY` in `.env`, then restart the server. |
| `write refused: approval ... was already used` | Use a new approval ID, or delete `.gateway_state.json`. |
| No traces in LangSmith | Tracing is off by default. Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`, then restart. |

## Without Studio

This runs the graph to the approval, exits, then resumes from the saved checkpoint in a new process:

```bash
uv run python scripts/durable_resume.py start
uv run python scripts/durable_resume.py resume APR-2001
uv run python scripts/durable_resume.py history
```

To start over, delete `checkpoints.sqlite` and `.gateway_state.json`.

## Tests

```bash
uv run pytest
```

The tests use a fake model, so they need no API key.

## Input and output

**Input**

| Field | Required | Description |
|---|---|---|
| `document` | Yes | The application as plain text |
| `session_id` | No | Your ID for this review; the gateway uses it to prevent duplicate writes. Generated if omitted. |

**Resume payload** (sent when the graph is paused)

| Field | Description |
|---|---|
| `decision` | `"approve"` or `"reject"`; anything other than `"approve"` is treated as a rejection |
| `approval_id` | ID from your approval system; the gateway refuses the write without it |
| `approver` | Who decided; stored on the loan record |

**Outcome** (`outcome.status` in the final state)

| Status | Meaning |
|---|---|
| `booked` | The loan was written |
| `already_booked` | This session's loan already existed, so nothing was written again |
| `blocked_by_gateway` | The gateway refused the write |
| `not_booked` | The reviewer rejected it, or the approval expired |
| `referred (refer)` or `referred (decline)` | The model did not recommend approval, so it goes to a person |
| `failed_closed` | A check blocked the application, or its data could not be validated |

## Configuration

These are fields on `Context` in `graph.py`. Change them per assistant in Studio, or pass `context=` when you invoke the graph.

| Field | Default | Description |
|---|---|---|
| `model` | `anthropic:claude-sonnet-4-6` | Any `provider:model` string that [`init_chat_model`](https://docs.langchain.com/oss/python/langchain/models) accepts |
| `max_loan_amount` | `75000` | Applications above this fail the policy check |
| `max_dti` | `0.43` | Highest debt-to-income ratio, including the new payment |
| `approval_ttl_minutes` | `30` | How long an approval request stays valid |

To use another provider, install its integration (for example `uv add langchain-openai`), set its credentials in `.env`, and change `model`. The model must support structured output.

Environment variables are listed in [`.env.example`](.env.example). Tracing to LangSmith is off by default.

## Project layout

```
src/loan_approval/graph.py     State, nodes, routing and the compiled graph
src/loan_approval/gateway.py   Mock credit bureau and core system, with the approval checks
samples/                       Three synthetic applications: clean, prompt injection, invalid term
scripts/durable_resume.py      Pause in one process, resume in another
scripts/run_scenarios.py       Runs every path against a local server
tests/                         Tests for every path, with a fake model
docs/walkthrough.md            Guided tour in Studio
langgraph.json                 Tells the LangGraph CLI where the graph is
```

## Adapting it

1. **Your data:** replace `LoanApplication` and the prompt in `extract`.
2. **Your rules:** edit `policy_rules`, and move `ALLOWED_TERMS` and `BASE_APR` to wherever your rates and products are maintained.
3. **Your systems:** replace the two tools in `gateway.py`. Keep the checks on the write side: approval required, single use, idempotent per session.
4. **Your approval process:** send the notification from `request_approval`. Your approval UI then resumes the thread with the decision.
5. **Your guardrail:** replace the regex in `guardrail_screen` with a real service.
6. **Your storage:** use a production [checkpointer](https://docs.langchain.com/oss/python/langgraph/persistence) such as Postgres if you host the graph yourself.

## Limitations

- **Raw input is saved.** Redaction protects the model calls, but the original `document` stays in graph state, so it also appears in checkpoints and in traces if tracing is on. For real data, redact before you invoke the graph, or encrypt checkpoints and [mask trace inputs](https://docs.langchain.com/langsmith/mask-inputs-outputs).
- **PII detection is basic.** It only finds SSNs written as `123-45-6789` and 10–12 digit account numbers. Names, employers and other formats are not redacted.
- **The guardrail is a short regex.** It catches the sample and little else.
- **Approval IDs aren't verified.** The mock gateway checks that an ID is present and unused, not that it was really issued or that the approver had authority.
- **Expiry is checked on resume.** A paused run doesn't end by itself when its approval window closes.
- **Replaying re-executes.** Resuming from an earlier checkpoint runs the later steps again, including model calls. It does not undo a write that already happened.
- **The mock gateway uses a local JSON file** and isn't safe for concurrent use.

## License

[MIT](LICENSE)
