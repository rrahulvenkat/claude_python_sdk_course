"""Phase 2 build project: a ledger agent that answers questions by writing SQL.

    python ledger_agent.py "Which cost centre is most over budget in March 2026?"
    python ledger_agent.py                 # interactive: ask follow-up questions
    python ledger_agent.py --model claude-sonnet-5-5 --max-turns 12

Interactive commands:  /reset  /cost  /quit

The first run creates ledger.db next to this script: a small SQLite general
ledger with accounts, cost centres, six months of entries and a budget.
SQLite ships with Python, so there is nothing extra to install.

How it works (Phase 2 notes, sections 3 to 5 and 9):
    - two tools: get_schema (what tables exist) and run_sql (read-only SELECT)
    - a hand-written agent loop that runs while stop_reason == "tool_use"
    - every tool failure goes back to Claude as a tool_result with is_error
    - guardrails: read-only connection, SELECT-only check, row cap, query
      timeout, and a cap on the number of turns

Setup is the same as Phase 1:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic
from anthropic import Anthropic

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
DEFAULT_DB = Path(__file__).with_name("ledger.db")
MAX_TOKENS = 2048
MAX_ROWS = 50  # rows returned to Claude per query
QUERY_TIMEOUT_S = 5.0

# USD per million tokens (input, output). Standard rates from
# https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-10.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100,000 tokens
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
}

SYSTEM = """You are a finance analyst assistant. You answer questions about a \
company's general ledger, which is held in a SQLite database.

Rules:
- Call get_schema before your first query in a conversation.
- Use run_sql for every number you report. Never estimate or invent a figure.
- If a query fails, read the error, fix the SQL and try again.
- Amounts are in MYR. Show them with thousands separators and 2 decimal places.
- Answer concisely: the figure first, then one line on how it was calculated."""


# --------------------------------------------------------------------------
# Sample database
# --------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE accounts (
    account_code TEXT PRIMARY KEY,
    account_name TEXT NOT NULL,
    account_type TEXT NOT NULL CHECK (account_type IN ('revenue', 'expense'))
);
CREATE TABLE cost_centres (
    cc_code TEXT PRIMARY KEY,
    cc_name TEXT NOT NULL
);
CREATE TABLE ledger (
    entry_id     INTEGER PRIMARY KEY,
    entry_date   TEXT NOT NULL,            -- ISO date, e.g. 2026-03-14
    account_code TEXT NOT NULL REFERENCES accounts (account_code),
    cc_code      TEXT NOT NULL REFERENCES cost_centres (cc_code),
    description  TEXT NOT NULL,
    amount       REAL NOT NULL             -- always positive, in MYR
);
CREATE TABLE budget (
    cc_code      TEXT NOT NULL REFERENCES cost_centres (cc_code),
    account_code TEXT NOT NULL REFERENCES accounts (account_code),
    month        TEXT NOT NULL,            -- 'YYYY-MM'
    amount       REAL NOT NULL,            -- always positive, in MYR
    PRIMARY KEY (cc_code, account_code, month)
);
"""

SCHEMA_NOTES = """Notes:
- Amounts are always positive. accounts.account_type says whether a line is revenue or expense.
- ledger.entry_date is an ISO date string. Get the month with strftime('%Y-%m', entry_date).
- budget.month is 'YYYY-MM', so it joins to that strftime expression.
- An expense is over budget when actual spend is greater than the budget amount.
- Data covers 2026-01 to 2026-06. Currency is MYR.
- Queries are read-only and return at most 50 rows, so aggregate in SQL."""

ACCOUNTS = [
    ("4000", "Sales revenue", "revenue"),
    ("5000", "Cost of goods sold", "expense"),
    ("6100", "Salaries", "expense"),
    ("6200", "Rent", "expense"),
    ("6300", "Marketing", "expense"),
    ("6400", "Travel", "expense"),
    ("6500", "Software subscriptions", "expense"),
]
COST_CENTRES = [
    ("4410", "Sales"),
    ("4420", "Marketing"),
    ("4430", "Operations"),
    ("4440", "Finance"),
    ("4450", "IT"),
]
# Monthly budget per (cost centre, account), in MYR.
MONTHLY_BUDGET = {
    ("4410", "4000"): 420_000,
    ("4430", "5000"): 180_000,
    ("4410", "6100"): 60_000,
    ("4420", "6100"): 35_000,
    ("4430", "6100"): 48_000,
    ("4440", "6100"): 30_000,
    ("4450", "6100"): 40_000,
    ("4430", "6200"): 22_000,
    ("4420", "6300"): 25_000,
    ("4410", "6400"): 12_000,
    ("4420", "6400"): 4_000,
    ("4440", "6400"): 1_500,
    ("4450", "6500"): 18_000,
    ("4440", "6500"): 2_500,
}
MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]


def build_sample_db(path: Path) -> None:
    """Create a small, deterministic general ledger. Same data on every machine."""
    rng = random.Random(42)
    account_names = {code: name for code, name, _ in ACCOUNTS}
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executemany("INSERT INTO accounts VALUES (?, ?, ?)", ACCOUNTS)
        conn.executemany("INSERT INTO cost_centres VALUES (?, ?)", COST_CENTRES)

        for month in MONTHS:
            for (cc, account), budget in MONTHLY_BUDGET.items():
                conn.execute("INSERT INTO budget VALUES (?, ?, ?, ?)", (cc, account, month, budget))

                actual = budget * rng.uniform(0.86, 1.10)
                if (cc, account, month) == ("4420", "6300", "2026-03"):
                    actual = budget * 1.90  # the planted story: a campaign overran in March

                parts = rng.randint(2, 4)  # split the month into a few postings
                weights = [rng.uniform(0.5, 1.5) for _ in range(parts)]
                for i, weight in enumerate(weights, start=1):
                    day = rng.randint(1, 28)
                    conn.execute(
                        "INSERT INTO ledger (entry_date, account_code, cc_code, description, amount) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            f"{month}-{day:02d}",
                            account,
                            cc,
                            f"{account_names[account]} posting {i} of {parts}",
                            round(actual * weight / sum(weights), 2),
                        ),
                    )
        conn.commit()
    finally:
        conn.close()


def open_read_only(path: Path) -> sqlite3.Connection:
    """Guardrail 1: the connection itself cannot write, whatever SQL arrives."""
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


# --------------------------------------------------------------------------
# The tools: Python functions plus the definitions Claude sees
# --------------------------------------------------------------------------


def get_schema(conn: sqlite3.Connection) -> str:
    counts = []
    for table in ("accounts", "cost_centres", "ledger", "budget"):
        (n,) = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        counts.append(f"{table}: {n} rows")
    return f"{SCHEMA_SQL.strip()}\n\n{SCHEMA_NOTES}\n\nRow counts: {', '.join(counts)}"


def run_sql(conn: sqlite3.Connection, query: str) -> str:
    statement = query.strip().rstrip(";").strip()
    first_word = statement.split(None, 1)[0].lower() if statement else ""

    # Guardrail 2: only SELECT statements get as far as the database.
    if first_word not in ("select", "with"):
        raise ValueError(
            "Only read-only queries are allowed. Send one SELECT statement "
            "(it may start with WITH)."
        )

    # Guardrail 3: abort a query that runs too long.
    deadline = time.monotonic() + QUERY_TIMEOUT_S
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cursor = conn.execute(statement)
        rows = cursor.fetchmany(MAX_ROWS + 1)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        # An instructive message lets Claude fix its own SQL.
        detail = str(exc).rstrip(".")
        if "interrupted" in detail:
            hint = f"The query ran longer than {QUERY_TIMEOUT_S:.0f} seconds and was stopped. Simplify it."
        elif "no such" in detail:
            hint = "Check table and column names with get_schema."
        elif "readonly" in detail:
            hint = "The database is read-only. Send a SELECT statement."
        else:
            hint = "Send exactly one valid SQLite SELECT statement."
        raise ValueError(f"SQLite error: {detail}. {hint}") from exc
    finally:
        conn.set_progress_handler(None, 0)

    # Guardrail 4: cap what goes back into the context window.
    truncated = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    return json.dumps(
        {
            "columns": [column[0] for column in cursor.description],
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
    )


TOOLS = [
    {
        "name": "get_schema",
        "description": (
            "Returns the database schema: the CREATE TABLE statement for every "
            "table, notes on how amounts and dates are stored, and row counts. "
            "Call it once before writing your first query, and again only if a "
            "query fails because of a table or column name. It takes no arguments "
            "and returns no ledger data."
        ),
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "run_sql",
        "description": (
            "Runs one read-only SQLite SELECT statement against the general ledger "
            "and returns JSON with 'columns', 'rows', 'row_count' and 'truncated'. "
            "Use it for every figure you report. At most 50 rows come back and "
            "'truncated' is true when more matched, so aggregate with SUM, COUNT "
            "and GROUP BY instead of fetching raw entries. INSERT, UPDATE, DELETE "
            "and any other non-SELECT statement is rejected. On a SQL error the "
            "result explains what went wrong so you can correct the query."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A single SQLite SELECT statement. It may start with WITH.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


def execute(conn: sqlite3.Connection, block) -> dict:
    """Run one tool_use block and build the tool_result that answers it."""
    handlers = {
        "get_schema": lambda: get_schema(conn),
        "run_sql": lambda query: run_sql(conn, query),
    }
    try:
        content = handlers[block.name](**block.input)
        return {"type": "tool_result", "tool_use_id": block.id, "content": content}
    except Exception as exc:
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": f"{type(exc).__name__}: {exc}",
            "is_error": True,
        }


# --------------------------------------------------------------------------
# The agent loop
# --------------------------------------------------------------------------


class AgentError(Exception):
    """The agent could not produce an answer for a reason worth telling the user."""


@dataclass
class Stats:
    turns: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add_usage(self, usage) -> None:
        self.turns += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens

    def merge(self, other: "Stats") -> None:
        self.turns += other.turns
        self.tool_calls += other.tool_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens

    def summary(self, model: str) -> str:
        line = (
            f"{self.turns} turns | {self.tool_calls} tool calls | "
            f"in {self.input_tokens} | out {self.output_tokens}"
        )
        if model in PRICES:
            p_in, p_out = PRICES[model]
            cost = (self.input_tokens * p_in + self.output_tokens * p_out) / 1_000_000
            line += f" | ${cost:.6f}"
        return line


def trace(block, result: dict) -> None:
    """Print what Claude asked for and what came back."""
    if block.name == "run_sql":
        print(f"  run_sql: {' '.join(str(block.input.get('query', '')).split())}")
    else:
        print(f"  {block.name}()")

    if result.get("is_error"):
        print(f"    -> ERROR {result['content']}")
    elif block.name == "run_sql":
        payload = json.loads(result["content"])
        more = " (truncated)" if payload["truncated"] else ""
        print(f"    -> {payload['row_count']} rows{more}")
    else:
        print(f"    -> {len(result['content'])} characters of schema")


def answer(
    client: Anthropic,
    conn: sqlite3.Connection,
    messages: list,
    question: str,
    *,
    model: str,
    max_turns: int,
    stats: Stats,
    verbose: bool = True,
):
    """Run the agent loop for one question and return the final message.

    `messages` is the running conversation and is extended in place. If
    anything goes wrong, this question's messages are removed again so the
    history is still valid for the next question. `stats` is updated as the
    loop runs, so tokens spent on a failed attempt are still counted.
    """
    rollback_to = len(messages)
    messages.append({"role": "user", "content": question})

    try:
        for _ in range(max_turns):
            response = client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                tools=TOOLS,  # the same tools on every request
                messages=messages,
            )
            stats.add_usage(response.usage)

            if response.stop_reason == "max_tokens":
                raise AgentError("the reply was cut off at max_tokens. Raise MAX_TOKENS.")
            if response.stop_reason == "refusal" or not response.content:
                raise AgentError("Claude declined this request.")

            # Unchanged content: thinking and tool_use blocks must go back as they came.
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                return response  # final answer

            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                result = execute(conn, block)  # one result per call, even on failure
                stats.tool_calls += 1
                if verbose:
                    trace(block, result)
                results.append(result)

            # All results for this turn go back in ONE user message.
            messages.append({"role": "user", "content": results})

        raise AgentError(f"no final answer after {max_turns} turns. Try --max-turns.")
    except BaseException:
        del messages[rollback_to:]
        raise


def text_of(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def ask(client, conn, messages, question, args, totals: Stats) -> bool:
    """Answer one question and print the result. Returns False on a fatal error."""
    stats = Stats()
    try:
        final = answer(
            client,
            conn,
            messages,
            question,
            model=args.model,
            max_turns=args.max_turns,
            stats=stats,
            verbose=not args.quiet,
        )
    except AgentError as e:
        print(f"[agent stopped: {e}]")
        print(f"[{stats.summary(args.model)}]")
        return True
    except anthropic.AuthenticationError:
        print("[API key rejected. Check ANTHROPIC_API_KEY.]")
        return False
    except anthropic.RateLimitError as e:
        print(f"[rate limited after the SDK's retries. Request ID: {e.request_id}]")
        return True
    except anthropic.APIConnectionError:
        print("[no response: network failure or timeout. Try again.]")
        return True
    except anthropic.APIStatusError as e:
        print(f"[API error {e.status_code} {e.type}: {e.api_message} | request {e.request_id}]")
        return True
    finally:
        totals.merge(stats)  # count tokens even when the attempt failed

    print(f"\n{text_of(final)}")
    print(f"[{stats.summary(args.model)}]")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions of a sample general ledger.")
    parser.add_argument("question", nargs="?", help="ask once and exit; omit for interactive mode")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--max-turns", type=int, default=10, help="cap on API calls per question")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="path to the SQLite file")
    parser.add_argument("--quiet", action="store_true", help="hide the tool-call trace")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1

    if not args.db.exists():
        build_sample_db(args.db)
        print(f"[created sample database {args.db.name}]")

    client = Anthropic()
    conn = open_read_only(args.db)
    messages: list = []  # the conversation, including every tool_use and tool_result
    totals = Stats()

    try:
        if args.question:
            return 0 if ask(client, conn, messages, args.question, args, totals) else 1

        print(f"Ledger agent on {args.model}. Ask a question, or /reset, /cost, /quit.")
        while True:
            try:
                line = input("\nledger> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line == "/reset":
                messages.clear()
                print("[conversation cleared]")
                continue
            if line == "/cost":
                print(f"[session: {totals.summary(args.model)}]")
                continue
            if line.startswith("/"):
                print("[commands: /reset  /cost  /quit]")
                continue
            if not ask(client, conn, messages, line, args, totals):
                return 1

        print(f"Session total: {totals.summary(args.model)}")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
