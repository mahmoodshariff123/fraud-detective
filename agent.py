"""
agent.py - Stage 3: the AI detective.

Isolation Forest is fast but can't tell a criminal from a traveller: it
flags anyone unusual. So we give each suspect to a second detective,
Claude, which investigates like a human fraud analyst would:

    Isolation Forest  ->  5 suspects  ->  Claude investigates each one
                                          (SQL + policy search)
                                      ->  verdict + evidence for each

The agent loop (the heart of every AI agent):
    1. Send Claude the case, plus a list of tools it may use.
    2. Claude answers with either a tool request ("run this SQL") or a
       final verdict.
    3. If it asked for a tool, run the tool here and send back the result.
    4. Repeat until Claude submits its verdict.

Claude never touches the database directly: it asks, and this file decides
whether to run the request (see sql_tool.py for the safety rules).

Run it with:   python agent.py      (needs Claude API access; costs money)
Then score it: python score.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import isolation_forest
import sql_tool
from policy_search import PolicySearch
from set_key import load_saved_key

MODEL = "claude-opus-5-5"
EFFORT = "high"        # how hard Claude thinks: low, medium, high, xhigh or max
MAX_TOKENS = 16000     # the most Claude may write in one reply
MAX_TURNS = 25         # safety limit: stop an investigation that runs too long
RESULTS_FILE = Path(__file__).parent / "results" / "agent_run.json"

# US$ per million tokens for claude-opus-5-5, to estimate what a run costs.
PRICE_INPUT, PRICE_OUTPUT = 4.00, 20.00
CACHE_WRITE_MULTIPLIER, CACHE_READ_MULTIPLIER = 1.25, 0.10

SYSTEM_PROMPT = f"""You are a fraud analyst at a retail bank.

An automated anomaly detector has flagged a customer as unusual this month.
The detector only finds unusual behaviour, so many flagged customers are
innocent. Your job is to investigate the flagged customer and decide whether
the activity is fraud.

Use run_sql to examine the customer's profile, logins and transactions, and
compare unusual activity with the customer's own normal pattern earlier and
later in the month. Use search_policy to check the bank's fraud policies
before deciding, and cite the policy ids you relied on.

Base your decision only on behaviour: logins, devices, countries, times and
money. Never use a customer's name, employer or salary level as a reason.
Every evidence item must state checkable facts from the data, such as the
time, country, device, amount or txn_id.

When you have finished, call submit_verdict once.

The bank's database (SQLite) has these tables:
{sql_tool.SCHEMA}"""

TOOLS = [
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SQLite SELECT query on the bank's database and get up "
            "to 50 rows back as text. Call it whenever you need facts about a "
            "customer's profile, logins or transactions. Filter by customer_id and "
            "order by time."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "One SQLite SELECT statement."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_policy",
        "description": (
            "Search the bank's fraud policy documents and get the most relevant "
            "sections. Call it before deciding, to check what the bank's rules say "
            "about the behaviour you found, for example travel abroad, account "
            "takeover, large transfers or fairness."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "What you want the policies to tell you."}},
            "required": ["question"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_verdict",
        "description": "Submit your final decision about the customer. Call it exactly once, when your investigation is complete.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "verdict": {"type": "string", "enum": ["fraud", "not_fraud"]},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "summary": {"type": "string", "description": "One or two sentences a fraud officer can read quickly."},
                "evidence": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Checkable facts from the data, each with times, countries, devices, amounts or txn_ids.",
                },
                "policies_cited": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ids of the policies you relied on, for example FP-01.",
                },
            },
            "required": ["customer_id", "verdict", "confidence", "summary", "evidence", "policies_cited"],
            "additionalProperties": False,
        },
    },
]


def run_tool(name, tool_input, policies, db_file=sql_tool.DB_FILE):
    """Run one tool Claude asked for. Returns (text for Claude, is_error)."""
    try:
        if name == "run_sql":
            return sql_tool.run_sql(tool_input["query"], db_file), False
        if name == "search_policy":
            return policies.search_as_text(tool_input["question"]), False
        return f"Unknown tool: {name}", True
    except (sql_tool.QueryRejected, sqlite3.Error) as error:
        # Send the error back, so Claude can fix its query and try again.
        return f"Error: {error}", True
    except KeyError as missing:
        return f"Error: missing input {missing}", True


def add_usage(totals, usage):
    """Add one reply's token counts to the running totals."""
    totals["input"] += usage.input_tokens or 0
    totals["output"] += usage.output_tokens or 0
    totals["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0) or 0
    totals["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0


def estimate_cost(totals):
    """Estimated cost in US$ (cached input is much cheaper)."""
    input_cost = PRICE_INPUT * (
        totals["input"]
        + totals["cache_write"] * CACHE_WRITE_MULTIPLIER
        + totals["cache_read"] * CACHE_READ_MULTIPLIER
    )
    return round((input_cost + PRICE_OUTPUT * totals["output"]) / 1_000_000, 4)


def investigate(customer_id, client, policies, log=print, db_file=sql_tool.DB_FILE):
    """Let Claude investigate one customer. Returns its verdict and a log of its steps."""
    messages = [{
        "role": "user",
        "content": f"Investigate customer {customer_id}. The anomaly detector flagged them as unusual this month.",
    }]
    totals = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
    steps = []          # what the agent did, step by step (shown later in the web app)
    reminded = False

    def record(kind, text):
        steps.append({"kind": kind, "text": text})
        log(f"  [{kind}] {text}")

    def finish(verdict=None, error=None):
        return {
            "customer_id": customer_id,
            "verdict": verdict["verdict"] if verdict else None,
            "details": verdict,
            "error": error,
            "steps": steps,
            "turns": turn + 1,
            "tokens": totals,
            "cost_usd": estimate_cost(totals),
        }

    for turn in range(MAX_TURNS):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},   # re-sent history is billed at the cache price
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                   # if Claude declines, another model retries
        )
        add_usage(totals, response.usage)

        if response.stop_reason == "refusal":
            return finish(error="Claude declined this request.")
        if response.stop_reason == "max_tokens":
            return finish(error="Reply was cut off (max_tokens).")

        for block in response.content:
            if block.type == "thinking" and block.thinking:
                record("thinking", block.thinking.strip())
            elif block.type == "text" and block.text.strip():
                record("says", block.text.strip())

        # Keep Claude's whole reply in the history, unchanged.
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [block for block in response.content if block.type == "tool_use"]
        if not tool_calls:
            if reminded:
                return finish(error="Claude stopped without a verdict.")
            reminded = True
            messages.append({"role": "user", "content": "Please finish by calling submit_verdict."})
            continue

        results, verdict = [], None
        for call in tool_calls:
            if call.name == "submit_verdict":
                verdict = dict(call.input)
                record("verdict", f"{verdict['verdict']} ({verdict['confidence']} confidence): {verdict['summary']}")
                continue
            what = call.input.get("query") or call.input.get("question", "")
            record(call.name, what)
            output, is_error = run_tool(call.name, call.input, policies, db_file)
            record("error" if is_error else "result", output if len(output) < 600 else output[:600] + " ...")
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": output, "is_error": is_error})

        if verdict:
            return finish(verdict=verdict)
        messages.append({"role": "user", "content": results})

    return finish(error=f"No verdict after {MAX_TURNS} turns.")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import anthropic  # imported here, so the offline tests run without it

    load_saved_key()                # the key saved by set_key.py, if this terminal has none
    client = anthropic.Anthropic()  # finds your API key or `ant auth login` sign-in by itself
    policies = PolicySearch()
    suspects = list(isolation_forest.find_suspects().index)
    print(f"Isolation Forest flagged: {', '.join(suspects)}")

    results = []
    for customer_id in suspects:
        print(f"\n=== Investigating {customer_id} ===")
        try:
            results.append(investigate(customer_id, client, policies))
        except anthropic.AuthenticationError:
            print("Claude API rejected the key. Create a new one, then run: python set_key.py")
            return
        except TypeError as error:
            # The SDK raises this when it finds no API key or sign-in at all.
            if "authentication method" not in str(error):
                raise
            print("Claude API access is not set up yet. Run: python set_key.py")
            return
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as error:
            print(f"API problem, stopping: {error}")
            break

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    for r in results:
        print(f"  {r['customer_id']}: {r['verdict'] or 'ERROR: ' + r['error']}  "
              f"({r['turns']} turns, ~${r['cost_usd']:.2f})")
    print(f"  Total estimated cost: ${sum(r['cost_usd'] for r in results):.2f}")
    print(f"\nSaved to {RESULTS_FILE.relative_to(Path(__file__).parent)}. Run python score.py to mark it.")


if __name__ == "__main__":
    main()
