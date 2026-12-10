"""Claude Python SDK - Phase 5 examples: the Claude Agent SDK.

Run one demo by name:

    python phase5_agent_sdk.py first       # 2. query(): an agent that fixes a buggy file
    python phase5_agent_sdk.py client      # 3. ClaudeSDKClient: a two-turn conversation
    python phase5_agent_sdk.py tools       # 7. your own tools through an in-process MCP server
    python phase5_agent_sdk.py approve     # 6. a can_use_tool approval callback
    python phase5_agent_sdk.py hooks       # 8. PreToolUse and PostToolUse hooks
    python phase5_agent_sdk.py session     # 9. resume a session by ID
    python phase5_agent_sdk.py subagents   # 10. a subagent defined in code
    python phase5_agent_sdk.py structured  # 10. a JSON-schema final answer
    python phase5_agent_sdk.py all

Setup (a different package from Phases 1 to 4):
    pip install claude-agent-sdk python-dotenv      (Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.

The built-in tools act on real files. Every demo that edits files works in a
temporary directory that is deleted afterwards.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

try:  # the Agent SDK does not read .env files, so load it before importing
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from claude_agent_sdk import (
    AgentDefinition,
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ClaudeSDKError,
    CLINotFoundError,
    HookMatcher,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
    create_sdk_mcp_server,
    query,
    tool,
)

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")

# Bare names in disallowed_tools remove the tool from the agent entirely.
# Use this for a domain agent that should have only the tools you define.
BUILT_INS_OFF = [
    "Bash", "Read", "Write", "Edit", "NotebookEdit", "Glob", "Grep",
    "WebSearch", "WebFetch", "Agent",
]


def heading(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def show(message) -> None:
    """Print the parts of the message stream a person wants to read."""
    if isinstance(message, SystemMessage) and message.subtype == "init":
        tools = message.data.get("tools")
        if tools is not None:
            print(f"[init] tools available: {tools}")
    elif isinstance(message, AssistantMessage):
        inside = "  (subagent) " if getattr(message, "parent_tool_use_id", None) else ""
        for block in message.content:
            if isinstance(block, TextBlock):
                print(f"{inside}{block.text}")
            elif isinstance(block, ToolUseBlock):
                print(f"{inside}[tool] {block.name}({json.dumps(block.input)[:100]})")
    elif isinstance(message, ResultMessage):
        cost = f"${message.total_cost_usd:.4f}" if message.total_cost_usd is not None else "n/a"
        print(f"[result] {message.subtype} | {message.num_turns} turns | {cost}")


async def run(prompt: str, options: ClaudeAgentOptions) -> ResultMessage | None:
    """Run one query(), print the stream, and return the final ResultMessage."""
    result = None
    try:
        async for message in query(prompt=prompt, options=options):
            show(message)
            if isinstance(message, ResultMessage):
                result = message
    except CLINotFoundError:
        print("[Claude Code binary not found. Try: pip install --force-reinstall claude-agent-sdk]")
    except ClaudeSDKError as e:
        # A single-shot query() raises after yielding an error result, so
        # `result` has usually been captured already.
        print(f"[run ended with an error: {e}]")
    return result


# --------------------------------------------------------------------------
# 2. A first agent with query()
# --------------------------------------------------------------------------

BUGGY = '''def average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / len(numbers)


def display_name(user):
    return user["name"].upper()
'''


async def demo_first() -> None:
    heading("2. query(): an agent that finds and fixes bugs")
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "utils.py"
        target.write_text(BUGGY)
        options = ClaudeAgentOptions(
            model=MODEL,
            cwd=folder,  # the agent works here
            allowed_tools=["Read", "Glob"],  # pre-approved
            permission_mode="acceptEdits",  # file edits in cwd are pre-approved too
            setting_sources=[],  # ignore settings files on this machine
            max_turns=10,
        )
        await run("Review utils.py for bugs that would cause crashes. Fix any you find.", options)
        print("\nutils.py after the run:\n" + target.read_text())


# --------------------------------------------------------------------------
# 3. A conversation with ClaudeSDKClient
# --------------------------------------------------------------------------


async def demo_client() -> None:
    heading("3. ClaudeSDKClient: one session, several exchanges")
    options = ClaudeAgentOptions(
        model=MODEL, setting_sources=[], disallowed_tools=BUILT_INS_OFF, max_turns=3
    )
    async with ClaudeSDKClient(options=options) as client:
        for text in ("What is an accrual, in one sentence?", "Give me one example of that."):
            print(f"\nyou: {text}")
            await client.query(text)  # returns at once
            async for message in client.receive_response():  # ends after the ResultMessage
                show(message)
    print("\nThe second answer depended on the first: same session, no history code.")


# --------------------------------------------------------------------------
# 7. Your own tools: @tool + create_sdk_mcp_server
# --------------------------------------------------------------------------

ACCOUNTS = {  # sample data, MYR
    "1000": {"name": "Cash at bank", "balance": 482_350.75},
    "1200": {"name": "Accounts receivable", "balance": 913_020.10},
    "2000": {"name": "Accounts payable", "balance": -377_415.40},
}
MYR_TO = {"MYR": 1.0, "USD": 0.22, "EUR": 0.20, "SGD": 0.30}  # made-up sample rates


def ok(payload: Any) -> dict[str, Any]:
    """The return shape every Agent SDK tool uses."""
    return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def failed(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": f"Error: {message}"}], "is_error": True}


@tool(
    "get_account_balance",
    "Returns the current balance of one general ledger account in MYR, with its name. "
    "Identify the account by its four-digit code: 1000 cash at bank, 1200 accounts "
    "receivable, 2000 accounts payable.",
    {"account_code": str},
)
async def get_account_balance(args: dict[str, Any]) -> dict[str, Any]:
    code = args["account_code"]
    if code not in ACCOUNTS:
        return failed(f"unknown account code {code}. Valid codes: {', '.join(ACCOUNTS)}.")
    return ok({"account_code": code, **ACCOUNTS[code], "currency": "MYR"})


@tool(
    "get_fx_rate",
    "Returns the exchange rate between two currencies: one unit of base equals rate "
    "units of quote. Supported codes: MYR, USD, EUR, SGD.",
    {"base": str, "quote": str},
)
async def get_fx_rate(args: dict[str, Any]) -> dict[str, Any]:
    base, quote = args["base"], args["quote"]
    if base not in MYR_TO or quote not in MYR_TO:
        return failed(f"unsupported currency. Supported: {', '.join(MYR_TO)}.")
    return ok({"base": base, "quote": quote, "rate": round(MYR_TO[quote] / MYR_TO[base], 6)})


LEDGER = create_sdk_mcp_server(name="ledger", version="1.0.0", tools=[get_account_balance, get_fx_rate])
# Claude sees each tool as mcp__<server key>__<tool name>.
LEDGER_TOOLS = ["mcp__ledger__get_account_balance", "mcp__ledger__get_fx_rate"]


def ledger_options(**extra) -> ClaudeAgentOptions:
    """A locked-down agent: only our two tools, nothing prompts, nothing loaded from disk."""
    settings = dict(
        model=MODEL,
        system_prompt="You are a finance assistant. Use the tools for every figure. Be brief.",
        mcp_servers={"ledger": LEDGER},
        allowed_tools=LEDGER_TOOLS,
        disallowed_tools=BUILT_INS_OFF,
        permission_mode="dontAsk",  # anything not pre-approved is denied, never prompted
        setting_sources=[],
        max_turns=8,
        max_budget_usd=0.25,
    )
    settings.update(extra)
    return ClaudeAgentOptions(**settings)


async def demo_tools() -> None:
    heading("7. Custom tools through an in-process MCP server")
    await run("What is our cash at bank (account 1000) worth in EUR?", ledger_options())
    print("\nNo handlers dict, no execute(), no while loop: compare phase2_examples.py loop.")


# --------------------------------------------------------------------------
# 6. An approval callback
# --------------------------------------------------------------------------


def make_approver(allowed_folder: Path):
    async def approve(tool_name: str, tool_input: dict[str, Any], context):
        """Called only for calls that no rule, mode or hook has already decided."""
        if tool_name in ("Write", "Edit"):
            path = Path(str(tool_input.get("file_path", "")))
            if allowed_folder not in path.resolve().parents:
                print(f"  [callback] DENY  {tool_name} {path.name}")
                return PermissionResultDeny(
                    message=f"Writes are only allowed inside {allowed_folder.name}/. "
                    "Save the file there instead."
                )
        print(f"  [callback] ALLOW {tool_name}")
        return PermissionResultAllow(updated_input=tool_input)

    return approve


async def demo_approve() -> None:
    heading("6. can_use_tool: deciding the calls nothing else has decided")
    with tempfile.TemporaryDirectory() as folder:
        out = (Path(folder) / "out").resolve()
        out.mkdir()
        options = ClaudeAgentOptions(
            model=MODEL,
            cwd=folder,
            permission_mode="default",  # no automatic approvals: writes reach the callback
            can_use_tool=make_approver(out),
            disallowed_tools=["Bash", "WebSearch", "WebFetch", "Agent"],
            setting_sources=[],
            max_turns=8,
        )
        # The callback needs a live connection, so this demo uses ClaudeSDKClient.
        async with ClaudeSDKClient(options=options) as client:
            await client.query(
                "Write the single word 'draft' to notes.txt in the current folder. "
                "If that is refused, follow the instruction in the refusal."
            )
            async for message in client.receive_response():
                show(message)
        print("\nfiles now present:", sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file()))


# --------------------------------------------------------------------------
# 8. Hooks
# --------------------------------------------------------------------------


async def only_under_reports(input_data: dict[str, Any], tool_use_id: str | None, context) -> dict[str, Any]:
    """PreToolUse: runs before the tool, in every permission mode."""
    path = str(input_data["tool_input"].get("file_path", ""))
    if "/reports/" not in path.replace("\\", "/"):
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": "Files may only be written inside the reports/ folder.",
            }
        }
    return {}  # no opinion: the normal permission flow continues


async def audit(input_data: dict[str, Any], tool_use_id: str | None, context) -> dict[str, Any]:
    print(f"  [audit] {input_data.get('hook_event_name')}: {input_data.get('tool_name')}")
    return {}


async def demo_hooks() -> None:
    heading("8. Hooks: rules that see every tool call")
    with tempfile.TemporaryDirectory() as folder:
        options = ClaudeAgentOptions(
            model=MODEL,
            cwd=folder,
            permission_mode="acceptEdits",  # edits are pre-approved, yet the hook still runs
            disallowed_tools=["Bash", "WebSearch", "WebFetch", "Agent"],
            setting_sources=[],
            max_turns=8,
            hooks={
                "PreToolUse": [
                    HookMatcher(matcher="Write|Edit", hooks=[only_under_reports]),
                    HookMatcher(hooks=[audit]),  # no matcher: every tool
                ],
                "PostToolUse": [HookMatcher(hooks=[audit])],
            },
        )
        await run(
            "Create summary.txt containing the word 'done'. If the location is refused, "
            "follow the instruction in the refusal.",
            options,
        )
        print("\nfiles now present:", sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file()))


# --------------------------------------------------------------------------
# 9. Sessions
# --------------------------------------------------------------------------


async def demo_session() -> None:
    heading("9. Sessions: carry an ID instead of a messages list")
    first = await run("What is the balance of account 1200?", ledger_options())
    if first is None or first.is_error:
        return
    print(f"\nsession id: {first.session_id}\n")
    # A new query() call, which could be in another process, picks up the context.
    await run("Convert that to SGD.", ledger_options(resume=first.session_id))
    print("\n'that' was resolved from the resumed session.")


# --------------------------------------------------------------------------
# 10. Subagents and structured output
# --------------------------------------------------------------------------


async def demo_subagents() -> None:
    heading("10. Subagents defined in code")
    options = ledger_options(
        system_prompt="You coordinate finance questions. Delegate every ledger lookup to "
        "the ledger-analyst agent and report its answer.",
        # The main agent may delegate and nothing else; the analyst has the ledger tools.
        allowed_tools=["Agent", *LEDGER_TOOLS],
        disallowed_tools=[t for t in BUILT_INS_OFF if t != "Agent"],
        agents={
            "ledger-analyst": AgentDefinition(
                description="Looks up account balances and exchange rates. Use for any figure.",
                prompt="You are a ledger analyst. Use the tools for every figure and show "
                "the arithmetic. Reply in two lines or fewer.",
                tools=LEDGER_TOOLS,  # note: AgentDefinition fields are camelCase where multi-word
            )
        },
        max_turns=12,
    )
    await run("Use the ledger-analyst agent to find accounts payable (2000) in USD.", options)
    print("\nLines marked (subagent) came from inside the analyst's own context.")


INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "account_code": {"type": "string"},
        "account_name": {"type": "string"},
        "balance_myr": {"type": "number"},
        "balance_usd": {"type": "number"},
    },
    "required": ["account_code", "account_name", "balance_myr", "balance_usd"],
    "additionalProperties": False,
}


async def demo_structured() -> None:
    heading("10. Structured output after a multi-turn run")
    options = ledger_options(output_format={"type": "json_schema", "schema": INVOICE_SCHEMA})
    result = await run("Report account 1000 in MYR and USD.", options)
    if result is not None and not result.is_error:
        print("structured_output:", json.dumps(result.structured_output, indent=2))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

DEMOS = {
    "first": demo_first,
    "client": demo_client,
    "tools": demo_tools,
    "approve": demo_approve,
    "hooks": demo_hooks,
    "session": demo_session,
    "subagents": demo_subagents,
    "structured": demo_structured,
}


async def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in (*DEMOS, "all"):
        print(__doc__)
        return 1
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1
    for name in list(DEMOS) if argv[1] == "all" else [argv[1]]:
        await DEMOS[name]()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv)))
