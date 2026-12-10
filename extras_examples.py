"""Extras: SDK mechanics and API features the six phases did not need.

    python extras_examples.py raw       # HTTP headers: request ID and rate-limit counters
    python extras_examples.py pages     # pagination over list methods
    python extras_examples.py events    # streaming events, including a tool call
    python extras_examples.py stop      # stop sequences and metadata
    python extras_examples.py sysmsg    # a system message in the middle of a conversation
    python extras_examples.py search    # search_result blocks with citations
    python extras_examples.py budget    # a task budget for an agentic loop (beta)
    python extras_examples.py all

These go with sections 3 and 4 of the "Start Here" page.

Setup is the same as Phase 1:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.
"""

from __future__ import annotations

import json
import os
import sys

import anthropic
from anthropic import Anthropic

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")

BALANCE_TOOL = {
    "name": "get_balance",
    "description": "Return the closing balance of one general-ledger account for one month.",
    "input_schema": {
        "type": "object",
        "properties": {
            "account": {"type": "string", "description": "Account name, e.g. 'Travel'"},
            "month": {"type": "string", "description": "Month as YYYY-MM"},
        },
        "required": ["account", "month"],
        "additionalProperties": False,
    },
    "strict": True,
}


def text_of(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


# --------------------------------------------------------------------------
# 1. Raw responses: reading HTTP headers
# --------------------------------------------------------------------------


def demo_raw(client: Anthropic) -> None:
    raw = client.messages.with_raw_response.create(
        model=MODEL,
        max_tokens=50,
        messages=[{"role": "user", "content": "Reply with the single word: ready"}],
    )
    print("request-id:", raw.headers.get("request-id"))
    for name in (
        "anthropic-ratelimit-requests-remaining",
        "anthropic-ratelimit-input-tokens-remaining",
        "anthropic-ratelimit-output-tokens-remaining",
    ):
        print(f"{name}: {raw.headers.get(name)}")
    message = raw.parse()  # the same object create() returns
    print("text:", text_of(message).strip())
    print("as dict keys:", sorted(message.to_dict())[:6], "...")


# --------------------------------------------------------------------------
# 2. Pagination
# --------------------------------------------------------------------------


def demo_pages(client: Anthropic) -> None:
    print("models, auto-paginated:")
    for count, model in enumerate(client.models.list(limit=5), start=1):
        print(f"  {model.id}")
        if count >= 8:  # the loop would fetch every page; stop early for the demo
            break

    page = client.messages.batches.list(limit=5)  # one page, handled by hand
    print(f"\nbatches on the first page: {len(page.data)}; more pages: {page.has_next_page()}")
    if page.has_next_page():
        page = page.get_next_page()
        print(f"batches on the second page: {len(page.data)}")


# --------------------------------------------------------------------------
# 3. Streaming events, with a tool call in the stream
# --------------------------------------------------------------------------


def demo_events(client: Anthropic) -> None:
    counts: dict[str, int] = {}
    with client.messages.stream(
        model=MODEL,
        max_tokens=500,
        tools=[BALANCE_TOOL],
        messages=[{"role": "user", "content": "What was the Travel balance in March 2026?"}],
    ) as stream:
        for event in stream:
            counts[event.type] = counts.get(event.type, 0) + 1
            if event.type == "content_block_start":
                block = event.content_block
                label = f"tool_use {block.name}" if block.type == "tool_use" else block.type
                print(f"\n[block {event.index} starts: {label}]")
            elif event.type == "content_block_delta":
                if event.delta.type == "text_delta":
                    print(event.delta.text, end="", flush=True)
                elif event.delta.type == "input_json_delta":
                    print(f"  json fragment: {event.delta.partial_json!r}")
            elif event.type == "message_delta":
                print(f"\n[stop_reason: {event.delta.stop_reason}]")
        final = stream.get_final_message()

    print("events seen:", dict(sorted(counts.items())))
    for block in final.content:
        if block.type == "tool_use":  # take tool input from here, already parsed
            print("parsed tool input:", json.dumps(block.input))


# --------------------------------------------------------------------------
# 4. Stop sequences and metadata
# --------------------------------------------------------------------------


def demo_stop(client: Anthropic) -> None:
    message = client.messages.create(
        model=MODEL,
        max_tokens=200,
        stop_sequences=["END_OF_ENTRY"],
        metadata={"user_id": "u_8f3a"},  # an opaque ID of your end user, never personal data
        messages=[{
            "role": "user",
            "content": "Write a one-line journal narration for a rent accrual, then the "
                       "marker END_OF_ENTRY, then a second narration.",
        }],
    )
    print("stop_reason:", message.stop_reason)
    print("stop_sequence:", message.stop_sequence)
    print("text:", text_of(message).strip())
    print("(the marker and everything after it were never generated)")


# --------------------------------------------------------------------------
# 5. A system message in the middle of a conversation
# --------------------------------------------------------------------------


def demo_sysmsg(client: Anthropic) -> None:
    system = "You explain finance terms in one sentence."
    messages = [{"role": "user", "content": "What is an accrual?"}]
    first = client.messages.create(model=MODEL, max_tokens=150, system=system, messages=messages)
    print("before:", text_of(first).strip())

    messages.append({"role": "assistant", "content": first.content})
    messages.append({"role": "user", "content": "And a prepayment?"})
    # The top-level system prompt is untouched, so a cached prefix would still match.
    messages.append({"role": "system", "content": "From now on, answer for a ten-year-old and include an everyday example."})
    try:
        second = client.messages.create(model=MODEL, max_tokens=150, system=system, messages=messages)
    except anthropic.BadRequestError as e:
        print(f"[this model rejected a mid-conversation system message: {e}]")
        return
    print("after: ", text_of(second).strip())


# --------------------------------------------------------------------------
# 6. Search result blocks: citable results from your own search
# --------------------------------------------------------------------------

POLICY_HITS = [
    ("policy/travel-2026", "Travel Policy 2026",
     "Business class is permitted on flights longer than six hours. Shorter flights are economy."),
    ("policy/expenses-2026", "Expense Policy 2026",
     "Claims above MYR 500 need a receipt and line-manager approval within 30 days."),
]


def demo_search(client: Anthropic) -> None:
    results = [
        {
            "type": "search_result",
            "source": source,
            "title": title,
            "content": [{"type": "text", "text": text}],
            "citations": {"enabled": True},
        }
        for source, title, text in POLICY_HITS
    ]
    message = client.messages.create(
        model=MODEL,
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": [*results, {"type": "text", "text": "Can I fly business class to a city four hours away?"}],
        }],
    )
    for block in message.content:
        if block.type != "text":
            continue
        print(block.text, end="")
        for citation in getattr(block, "citations", None) or []:
            print(f"  [{citation.title}: \"{citation.cited_text[:60]}\"]", end="")
    print()


# --------------------------------------------------------------------------
# 7. Task budget (beta): an advisory token allowance for a whole loop
# --------------------------------------------------------------------------


def demo_budget(client: Anthropic) -> None:
    balances = {"Travel": 18250.0, "Marketing": 47500.0, "Rent": 12000.0}
    messages = [{"role": "user", "content": "Compare the March 2026 balances of Travel, Marketing and Rent, and say which is largest."}]
    spent = 0
    for turn in range(1, 7):  # the turn cap is still the hard stop
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=2000,
            betas=["task-budgets-2026-03-13"],
            output_config={"task_budget": {"type": "tokens", "total": 20000}},  # 20,000 is the minimum
            tools=[BALANCE_TOOL],
            messages=messages,
        )
        spent += response.usage.input_tokens + response.usage.output_tokens
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            print(text_of(response).strip())
            break
        results = []
        for block in response.content:
            if block.type == "tool_use":
                value = balances.get(block.input["account"])
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps({"balance": value}) if value is not None else "Unknown account",
                    "is_error": value is None,
                })
        messages.append({"role": "user", "content": results})
    print(f"[{turn} turn(s); {spent} tokens billed. The API does not report the remaining budget, so track it yourself.]")


DEMOS = {
    "raw": demo_raw,
    "pages": demo_pages,
    "events": demo_events,
    "stop": demo_stop,
    "sysmsg": demo_sysmsg,
    "search": demo_search,
    "budget": demo_budget,
}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in (*DEMOS, "all"):
        print(__doc__)
        return 1
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1
    client = Anthropic()
    names = list(DEMOS) if argv[1] == "all" else [argv[1]]
    for name in names:
        print(f"\n=== {name} ===")
        try:
            DEMOS[name](client)
        except anthropic.APIStatusError as e:
            print(f"[{type(e).__name__} {e.status_code}: {e}]")
        except anthropic.APIConnectionError as e:
            print(f"[could not reach the API: {e}]")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
