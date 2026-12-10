"""Phase 5 build project: the Phase 2 ledger agent, rebuilt on the Claude Agent SDK.

    python ledger_agent_sdk.py "Which expense line was most over budget in March 2026?"
    python ledger_agent_sdk.py                 # interactive, with follow-up questions

Keep this file next to ledger_agent.py from Phase 2. It imports the database
code and the two tool functions from there and replaces everything else:

    Phase 2 (ledger_agent.py)             here
    ------------------------------------  -----------------------------------
    TOOLS: two tool dicts                 two @tool functions
    execute(): dispatch and is_error      handled by the SDK
    answer(): the while loop, turn cap,   ClaudeSDKClient + max_turns
              rollback on failure
    messages list                         a session the SDK keeps
    Stats and cost arithmetic             ResultMessage.total_cost_usd
    trace(): printing each call           a PreToolUse hook

The guardrails inside run_sql() are unchanged, and they still matter: the SDK
decides WHETHER a tool may run, your function decides what it will accept.

Setup:
    pip install claude-agent-sdk anthropic python-dotenv      (Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

try:  # the Agent SDK does not read .env files, so load it before importing
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ClaudeSDKError,
    HookMatcher,
    ResultMessage,
    TextBlock,
    create_sdk_mcp_server,
    tool,
)

# The database, the schema text and the guarded SQL function come from Phase 2.
from ledger_agent import DEFAULT_DB, SYSTEM, build_sample_db, get_schema, open_read_only, run_sql

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
BUILT_INS_OFF = [
    "Bash", "Read", "Write", "Edit", "NotebookEdit", "Glob", "Grep",
    "WebSearch", "WebFetch", "Agent",
]


def make_ledger_server(conn: sqlite3.Connection):
    """Wrap the two Phase 2 functions as Agent SDK tools bound to one connection."""

    def text(value: str, *, error: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"content": [{"type": "text", "text": value}]}
        if error:
            result["is_error"] = True
        return result

    @tool(
        "get_schema",
        "Returns the database schema: the CREATE TABLE statement for every table, notes "
        "on how amounts and dates are stored, and row counts. Call it once before your "
        "first query. It takes no arguments and returns no ledger data.",
        {},
    )
    async def schema_tool(args: dict[str, Any]) -> dict[str, Any]:
        return text(get_schema(conn))

    @tool(
        "run_sql",
        "Runs one read-only SQLite SELECT statement against the general ledger and returns "
        "JSON with 'columns', 'rows', 'row_count' and 'truncated'. Use it for every figure "
        "you report. At most 50 rows come back, so aggregate with SUM and GROUP BY. "
        "Non-SELECT statements are rejected, and SQL errors come back with an explanation.",
        {"query": str},
    )
    async def sql_tool(args: dict[str, Any]) -> dict[str, Any]:
        try:
            return text(run_sql(conn, args["query"]))  # the same guardrails as Phase 2
        except ValueError as exc:
            return text(f"Error: {exc}", error=True)  # instructive, so Claude can retry

    return create_sdk_mcp_server(name="ledger", version="1.0.0", tools=[schema_tool, sql_tool])


async def trace(input_data: dict[str, Any], tool_use_id: str | None, context) -> dict[str, Any]:
    """PreToolUse hook: print each call. This replaces trace() from Phase 2."""
    name = str(input_data.get("tool_name", "")).removeprefix("mcp__ledger__")
    query_text = " ".join(str(input_data.get("tool_input", {}).get("query", "")).split())
    print(f"  {name}: {query_text}" if query_text else f"  {name}()")
    return {}


def build_options(conn: sqlite3.Connection, *, max_turns: int, budget: float, quiet: bool) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        model=MODEL,
        system_prompt=SYSTEM,  # our own prompt: this is not a coding agent
        mcp_servers={"ledger": make_ledger_server(conn)},
        allowed_tools=["mcp__ledger__get_schema", "mcp__ledger__run_sql"],
        disallowed_tools=BUILT_INS_OFF,  # no file, shell or web access at all
        permission_mode="dontAsk",  # nothing prompts: unlisted calls are denied
        setting_sources=[],  # same behaviour on every machine
        max_turns=max_turns,
        max_budget_usd=budget,
        hooks={} if quiet else {"PreToolUse": [HookMatcher(hooks=[trace])]},
    )


async def ask(client: ClaudeSDKClient, question: str) -> None:
    """Send one question on the open session and print the answer."""
    await client.query(question)
    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    print(f"\n{block.text}")
        elif isinstance(message, ResultMessage):
            # total_cost_usd is the SDK's own estimate: no price table needed here.
            cost = message.total_cost_usd
            money = f"${cost:.6f}" if cost is not None else "cost n/a"
            status = "ok" if not message.is_error else message.subtype
            print(f"[{status} | {message.num_turns} turns | {money} reported by the SDK]")


async def main() -> int:
    parser = argparse.ArgumentParser(description="The ledger agent on the Claude Agent SDK.")
    parser.add_argument("question", nargs="?", help="ask once and exit; omit for interactive mode")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--budget", type=float, default=0.50, help="spend cap per session in USD")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--quiet", action="store_true", help="hide the tool-call trace")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1
    if not args.db.exists():
        build_sample_db(args.db)
        print(f"[created sample database {args.db.name}]")

    conn = open_read_only(args.db)
    options = build_options(conn, max_turns=args.max_turns, budget=args.budget, quiet=args.quiet)
    try:
        async with ClaudeSDKClient(options=options) as client:  # one session for the whole chat
            if args.question:
                await ask(client, args.question)
                return 0
            print(f"Ledger agent (Agent SDK) on {MODEL}. Ask a question, or /quit.")
            while True:
                try:
                    line = (await asyncio.to_thread(input, "\nledger> ")).strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if line in ("/quit", "/exit"):
                    break
                if line:
                    await ask(client, line)
        return 0
    except ClaudeSDKError as e:
        print(f"[agent error: {e}]")
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
