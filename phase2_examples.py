"""Claude Python SDK - Phase 2 examples: Tool use.

Run one demo by name:

    python phase2_examples.py roundtrip   # 2-3. define a tool, one round trip by hand
    python phase2_examples.py loop        # 4. the agent loop, with a chained call
    python phase2_examples.py errors      # 5. a failing tool and is_error
    python phase2_examples.py parallel    # 5-6. parallel calls, and turning them off
    python phase2_examples.py choice      # 6. tool_choice: none and forced
    python phase2_examples.py runner      # 8. the SDK tool runner (beta)
    python phase2_examples.py all         # everything, in order

Setup is the same as Phase 1:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.

The "ledger" here is a few hard-coded sample accounts and made-up FX rates,
so the demos need no database. ledger_agent.py is the real build project.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache

import anthropic
from anthropic import Anthropic

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")

SYSTEM = (
    "You are a finance assistant. Use the tools for every figure you report. "
    "Never guess a balance or an exchange rate. Keep answers short."
)


# --------------------------------------------------------------------------
# The Python functions behind the tools. Claude never runs these: your code does.
# --------------------------------------------------------------------------

ACCOUNTS = {  # sample data, MYR
    "1000": {"name": "Cash at bank", "balance": 482_350.75},
    "1200": {"name": "Accounts receivable", "balance": 913_020.10},
    "2000": {"name": "Accounts payable", "balance": -377_415.40},
}
MYR_TO = {"MYR": 1.0, "USD": 0.22, "EUR": 0.20, "SGD": 0.30}  # made-up sample rates


def get_account_balance(account_code: str) -> dict:
    if account_code not in ACCOUNTS:
        # An instructive error tells Claude how to recover.
        raise ValueError(
            f"Unknown account code {account_code!r}. Valid codes: {', '.join(ACCOUNTS)}."
        )
    account = ACCOUNTS[account_code]
    return {
        "account_code": account_code,
        "name": account["name"],
        "balance": account["balance"],
        "currency": "MYR",
    }


def get_fx_rate(base: str, quote: str) -> dict:
    for code in (base, quote):
        if code not in MYR_TO:
            raise ValueError(f"Unsupported currency {code!r}. Supported: {', '.join(MYR_TO)}.")
    rate = MYR_TO[quote] / MYR_TO[base]
    return {"base": base, "quote": quote, "rate": round(rate, 6), "source": "sample rate, not live"}


HANDLERS = {"get_account_balance": get_account_balance, "get_fx_rate": get_fx_rate}


# --------------------------------------------------------------------------
# The tool definitions Claude sees. The description does most of the work.
# --------------------------------------------------------------------------

BALANCE_TOOL = {
    "name": "get_account_balance",
    "description": (
        "Returns the current balance of one general ledger account in MYR. "
        "Use it when the user asks for the balance of a specific account. "
        "The account is identified by its four-digit code, for example 1000 "
        "for cash at bank. It returns the account name, balance and currency, "
        "and nothing about individual transactions."
    ),
    "strict": True,  # input always matches the schema below
    "input_schema": {
        "type": "object",
        "properties": {
            "account_code": {
                "type": "string",
                "description": "Four-digit general ledger account code, e.g. 1000",
            }
        },
        "required": ["account_code"],
        "additionalProperties": False,
    },
}

FX_TOOL = {
    "name": "get_fx_rate",
    "description": (
        "Returns the exchange rate between two currencies as 'one unit of base "
        "equals rate units of quote'. Use it whenever an amount must be shown in "
        "a different currency: multiply the amount in the base currency by the "
        "rate. It returns a single rate and does not convert amounts itself."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "base": {
                "type": "string",
                "enum": ["MYR", "USD", "EUR", "SGD"],
                "description": "Currency you are converting FROM, e.g. MYR",
            },
            "quote": {
                "type": "string",
                "enum": ["MYR", "USD", "EUR", "SGD"],
                "description": "Currency you are converting TO, e.g. EUR",
            },
        },
        "required": ["base", "quote"],
        "additionalProperties": False,
    },
}

TOOLS = [BALANCE_TOOL, FX_TOOL]


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_client() -> Anthropic:
    return Anthropic()


def text_of(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


def heading(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def execute(block, handlers=HANDLERS) -> dict:
    """Run one tool_use block and build the tool_result that answers it."""
    try:
        handler = handlers[block.name]  # dispatch by tool name
        output = handler(**block.input)
        content = output if isinstance(output, str) else json.dumps(output)
        return {"type": "tool_result", "tool_use_id": block.id, "content": content}
    except Exception as exc:
        # Report the failure instead of crashing, so Claude can react to it.
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": f"{type(exc).__name__}: {exc}",
            "is_error": True,
        }


def run_agent(messages: list, *, tools=TOOLS, handlers=HANDLERS, max_turns: int = 8, **extra):
    """The agent loop: keep going while Claude asks for tools.

    `messages` is modified in place, so the caller keeps the full history.
    `extra` is passed through to messages.create (for example tool_choice).
    """
    client = get_client()
    for turn in range(1, max_turns + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=2048,
            system=SYSTEM,
            tools=tools,  # the same tools on every request
            messages=messages,
            **extra,
        )
        calls = [block for block in response.content if block.type == "tool_use"]
        print(
            f"[turn {turn}] stop_reason={response.stop_reason} | "
            f"blocks={[b.type for b in response.content]} | "
            f"in {response.usage.input_tokens} / out {response.usage.output_tokens}"
        )

        if response.stop_reason == "max_tokens":
            # A tool call may be cut off half-written: do not answer it.
            raise RuntimeError("Reply cut off at max_tokens. Raise max_tokens and retry.")

        # Append the content unchanged: thinking and tool_use blocks must go back as-is.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return response  # final answer

        results = []
        for block in calls:  # one result per tool_use block, even on failure
            result = execute(block, handlers)
            flag = "ERROR " if result.get("is_error") else ""
            print(f"    call   {block.name}({json.dumps(block.input)})")
            print(f"    result {flag}{result['content']}")
            results.append(result)

        # All results go back together, in ONE user message.
        messages.append({"role": "user", "content": results})

    raise RuntimeError(f"No final answer after {max_turns} turns")


# --------------------------------------------------------------------------
# 2-3. Define a tool, one round trip by hand
# --------------------------------------------------------------------------


def demo_roundtrip() -> None:
    heading("2-3. One round trip by hand")
    client = get_client()
    messages = [{"role": "user", "content": "What is the balance of account 1000?"}]

    # Request 1: Claude asks for the tool.
    response = client.messages.create(
        model=MODEL, max_tokens=1024, tools=[BALANCE_TOOL], messages=messages
    )
    print("stop_reason :", response.stop_reason)
    print("block types :", [block.type for block in response.content])

    tool_use = next((b for b in response.content if b.type == "tool_use"), None)
    if tool_use is None:
        print("Claude answered without the tool:", text_of(response))
        return
    print("tool_use    :", tool_use.id, tool_use.name, tool_use.input)

    # YOUR code runs the function.
    result = get_account_balance(**tool_use.input)
    print("our result  :", result)

    # Request 2: send the assistant turn back unchanged, then the tool_result.
    messages.append({"role": "assistant", "content": response.content})
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,  # ties the result to the call
                    "content": json.dumps(result),
                }
            ],
        }
    )
    final = client.messages.create(
        model=MODEL, max_tokens=1024, tools=[BALANCE_TOOL], messages=messages
    )
    print("stop_reason :", final.stop_reason)
    print("answer      :", text_of(final))
    print("history     :", [m["role"] for m in messages] + ["assistant"])


# --------------------------------------------------------------------------
# 4. The agent loop
# --------------------------------------------------------------------------


def demo_loop() -> None:
    heading("4. The agent loop (a chained call)")
    messages = [
        {"role": "user", "content": "What is our cash at bank (account 1000) worth in EUR?"}
    ]
    final = run_agent(messages)
    print("\nanswer:", text_of(final))
    print(f"history now holds {len(messages)} messages")
    print("Expect two tool turns: the balance first, then the FX rate.")


# --------------------------------------------------------------------------
# 5. Tool errors
# --------------------------------------------------------------------------


def demo_errors() -> None:
    heading("5. A failing tool and is_error")
    messages = [
        {
            "role": "user",
            "content": "What is the balance of account 9999? If it does not exist, "
            "tell me which account codes I can ask about.",
        }
    ]
    final = run_agent(messages)
    print("\nanswer:", text_of(final))
    print("The tool raised, the loop sent is_error=True, and Claude used the message.")


# --------------------------------------------------------------------------
# 5-6. Parallel tool calls
# --------------------------------------------------------------------------


def demo_parallel() -> None:
    heading("5-6. Parallel tool calls")
    question = "List the balances of accounts 1000, 1200 and 2000."

    print("a) Default: Claude may ask for several tools in one turn")
    final = run_agent([{"role": "user", "content": question}])
    print("answer:", text_of(final))

    print("\nb) disable_parallel_tool_use: at most one tool call per turn")
    final = run_agent(
        [{"role": "user", "content": question}],
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
    )
    print("answer:", text_of(final))
    print("\nCompare the turn counts: (a) should need fewer turns than (b).")


# --------------------------------------------------------------------------
# 6. tool_choice
# --------------------------------------------------------------------------


def demo_choice() -> None:
    heading("6. tool_choice")
    client = get_client()
    question = [{"role": "user", "content": "What is the balance of account 1200?"}]

    print("a) none: Claude cannot call tools, so it has to say it cannot look it up")
    response = client.messages.create(
        model=MODEL,
        max_tokens=300,
        system=SYSTEM,
        tools=TOOLS,
        tool_choice={"type": "none"},
        messages=question,
    )
    print("   stop_reason:", response.stop_reason)
    print("   text       :", text_of(response)[:200])

    print("\nb) forced: Claude must call get_fx_rate, whatever the question")
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=300,
            tools=TOOLS,
            tool_choice={"type": "tool", "name": "get_fx_rate"},
            messages=[{"role": "user", "content": "I am thinking about US dollars."}],
        )
        print("   stop_reason:", response.stop_reason)
        for block in response.content:
            if block.type == "tool_use":
                print("   forced call:", block.name, block.input)
    except anthropic.BadRequestError as e:
        # Sonnet 5.5, Opus 5.5 and Fable 5.2 reject 'any' and 'tool' with a 400.
        print(f"   {MODEL} rejects forced tool use: {e.api_message}")
        print("   On those models use 'auto' with strict tools, plus a prompt instruction.")


# --------------------------------------------------------------------------
# 8. The SDK tool runner (beta)
# --------------------------------------------------------------------------


def demo_runner() -> None:
    heading("8. The SDK tool runner (beta)")
    from anthropic import beta_tool  # imported here so the other demos run without it

    client = get_client()

    # The schema comes from the type hints and the docstring.
    @beta_tool
    def account_balance(account_code: str) -> str:
        """Returns the current balance of one general ledger account in MYR.

        Use it when the user asks for the balance of a specific account.
        It returns the account name, balance and currency as JSON.

        Args:
            account_code: Four-digit general ledger account code, e.g. 1000
        """
        return json.dumps(get_account_balance(account_code))

    @beta_tool
    def fx_rate(base: str, quote: str) -> str:
        """Returns the exchange rate between two currencies.

        One unit of base equals rate units of quote. Supported currency
        codes are MYR, USD, EUR and SGD.

        Args:
            base: Currency you are converting FROM, e.g. MYR
            quote: Currency you are converting TO, e.g. EUR
        """
        return json.dumps(get_fx_rate(base, quote))

    question = "What is our cash at bank (account 1000) worth in EUR? Use the tools."

    print("a) until_done(): run the whole loop, get the final message")
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=1024,
        max_iterations=8,  # the runner's own turn cap
        tools=[account_balance, fx_rate],
        messages=[{"role": "user", "content": question}],
    )
    final = runner.until_done()
    print("   answer:", text_of(final))

    print("\nb) iterate: see each message Claude sends along the way")
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=1024,
        max_iterations=8,
        tools=[account_balance, fx_rate],
        messages=[{"role": "user", "content": question}],
    )
    for message in runner:
        print("   message:", message.stop_reason, [block.type for block in message.content])

    print("\nCompare with demo 'loop': no handlers dict, no execute(), no while loop.")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

DEMOS = {
    "roundtrip": demo_roundtrip,
    "loop": demo_loop,
    "errors": demo_errors,
    "parallel": demo_parallel,
    "choice": demo_choice,
    "runner": demo_runner,
}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in (*DEMOS, "all"):
        print(__doc__)
        return 1
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1

    names = list(DEMOS) if argv[1] == "all" else [argv[1]]
    for name in names:
        DEMOS[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
