"""Claude Python SDK - Phase 1 examples: Core Messages API.

Run one demo by name:

    python phase1_examples.py first       # 1. first call
    python phase1_examples.py anatomy     # 2-3. request and response anatomy
    python phase1_examples.py system      # 4. system prompts
    python phase1_examples.py multiturn   # 5. conversation history
    python phase1_examples.py stream      # 6. streaming
    python phase1_examples.py async       # 7. async client, concurrent calls
    python phase1_examples.py errors      # 8. errors, retries, timeouts
    python phase1_examples.py cost        # 9. tokens and cost
    python phase1_examples.py all         # everything, in order

Setup:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    Put ANTHROPIC_API_KEY=sk-ant-... in a .env file next to this script,
    or export it in your shell.

Every demo makes real API calls. On the default model (Claude Haiku 5.5)
running all of them costs a small fraction of a US cent.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from functools import lru_cache

import anthropic
from anthropic import Anthropic, AsyncAnthropic

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# One place to change the model. Override with:  CLAUDE_MODEL=claude-sonnet-5-5
MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")

# USD per million tokens (input, output). Standard rates from
# https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-10.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100,000 tokens
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
}
HAIKU_LONG_PROMPT_TOKENS = 100_000
HAIKU_LONG_PROMPT_PRICES = (0.50, 2.50)

ACCOUNTANT = (
    "You are a management accountant writing for non-finance managers. "
    "Explain things in plain English, in under 80 words, with no preamble."
)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_client() -> Anthropic:
    """One client per process. It reads ANTHROPIC_API_KEY from the environment."""
    return Anthropic()


def text_of(message) -> str:
    """Join every text block in a Message. Select by type, never by position."""
    return "".join(block.text for block in message.content if block.type == "text")


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Price one call. Returns None for a model missing from PRICES."""
    if model not in PRICES:
        return None
    p_in, p_out = PRICES[model]
    if model == "claude-haiku-5-5" and input_tokens > HAIKU_LONG_PROMPT_TOKENS:
        p_in, p_out = HAIKU_LONG_PROMPT_PRICES
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


def heading(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# --------------------------------------------------------------------------
# 1. First call
# --------------------------------------------------------------------------


def demo_first() -> None:
    heading("1. First call")
    client = get_client()

    for model in client.models.list():
        print(model.id)

    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello, Claude. Reply in one sentence."}],
    )

    for block in message.content:
        if block.type == "text":
            print(block.text)


# --------------------------------------------------------------------------
# 2-3. Request and response anatomy
# --------------------------------------------------------------------------


def demo_anatomy() -> None:
    heading("2-3. Request and response anatomy")
    client = get_client()

    # max_tokens is deliberately tiny so the reply is cut off.
    message = client.messages.create(
        model=MODEL,
        max_tokens=20,
        messages=[{"role": "user", "content": "Explain double-entry bookkeeping."}],
    )

    print("id           :", message.id)
    print("model        :", message.model)
    print("role         :", message.role)
    print("block types  :", [block.type for block in message.content])
    print("stop_reason  :", message.stop_reason)
    print("usage        :", message.usage.input_tokens, "in /", message.usage.output_tokens, "out")
    print("request id   :", message._request_id)
    print("text         :", repr(text_of(message)))

    # Always branch on stop_reason before trusting a response.
    match message.stop_reason:
        case "end_turn":
            print("-> complete answer")
        case "max_tokens":
            print("-> truncated: raise max_tokens or ask Claude to continue")
        case "refusal":
            print("-> Claude declined: read message.stop_details")
        case other:
            print("-> other stop reason:", other)

    print("\nAs a dict (handy for logging):")
    print(message.to_dict())


# --------------------------------------------------------------------------
# 4. System prompts
# --------------------------------------------------------------------------


def demo_system() -> None:
    heading("4. System prompts")
    client = get_client()
    question = (
        "Revenue is 4% under budget but gross margin is up 1.2 points. "
        "What might explain that?"
    )

    plain = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": question}],
    )
    steered = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=ACCOUNTANT,  # top-level argument, not a message in the list
        messages=[{"role": "user", "content": question}],
    )

    print("--- without a system prompt ---")
    print(text_of(plain))
    print(f"[{plain.usage.output_tokens} output tokens]")
    print("\n--- with a system prompt ---")
    print(text_of(steered))
    print(f"[{steered.usage.output_tokens} output tokens]")


# --------------------------------------------------------------------------
# 5. Multi-turn conversations
# --------------------------------------------------------------------------


def demo_multiturn() -> None:
    heading("5. Multi-turn conversations")
    client = get_client()
    history: list = []

    def ask(user_text: str) -> str:
        history.append({"role": "user", "content": user_text})
        try:
            message = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=ACCOUNTANT,
                messages=history,  # the WHOLE conversation, every time
            )
        except Exception:
            history.pop()  # keep the history valid if the call fails
            raise
        # Append the content blocks unchanged, not just the text.
        history.append({"role": "assistant", "content": message.content})
        print(f"you   > {user_text}")
        print(f"claude> {text_of(message)}")
        print(
            f"        [{len(history)} messages in history, "
            f"{message.usage.input_tokens} input tokens this turn]\n"
        )
        return text_of(message)

    ask("My cost centre is 4410 and its annual budget is 120,000.")
    # This only works because the first turn was sent again:
    ask("What is 15% of that budget, and which cost centre is it for?")
    ask("And if I have spent 95,000 so far, what percentage is left?")

    print("Notice input tokens rising each turn: you pay for the history again.")


# --------------------------------------------------------------------------
# 6. Streaming
# --------------------------------------------------------------------------


def demo_stream() -> None:
    heading("6. Streaming")
    client = get_client()

    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": "Explain accruals in three sentences."}],
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
            final = stream.get_final_message()  # the complete Message
    except anthropic.APIStatusError as e:
        # Mid-stream errors arrive here. The HTTP status was already 200,
        # so match on e.type rather than on the status code.
        if e.type == "overloaded_error":
            print("\n[API overloaded mid-stream:", e.api_message, "]")
            return
        raise

    print()
    print("stop_reason:", final.stop_reason)
    print("usage      :", final.usage.input_tokens, "in /", final.usage.output_tokens, "out")

    print("\nRaw event types for a second, shorter request:")
    events = client.messages.create(
        model=MODEL,
        max_tokens=50,
        messages=[{"role": "user", "content": "Say hi in five words."}],
        stream=True,  # bare event iterator: no helpers, no final message
    )
    print(" -> ".join(event.type for event in events))


# --------------------------------------------------------------------------
# 7. Async client
# --------------------------------------------------------------------------

LEDGER_LINES = [
    "Office rent, March",
    "New CNC machine for plant 2",
    "Consulting fees billed to client",
    "Annual software subscription",
    "Sale of finished goods, invoice 8841",
    "Replacement laptop batteries",
]
CLASSIFIER = "Classify the ledger line as OPEX, CAPEX or REVENUE. Reply with one word."


async def classify(client: AsyncAnthropic, line: str, sem: asyncio.Semaphore) -> str:
    async with sem:  # cap how many requests are in flight at once
        message = await client.messages.create(
            model=MODEL,
            max_tokens=20,
            system=CLASSIFIER,
            messages=[{"role": "user", "content": line}],
        )
    return text_of(message).strip()


async def demo_async_main() -> None:
    heading("7. Async client")
    sem = asyncio.Semaphore(5)

    async with AsyncAnthropic() as client:
        start = time.perf_counter()
        sequential = [await classify(client, line, sem) for line in LEDGER_LINES]
        t_sequential = time.perf_counter() - start

        start = time.perf_counter()
        concurrent = await asyncio.gather(
            *(classify(client, line, sem) for line in LEDGER_LINES)
        )
        t_concurrent = time.perf_counter() - start

        for line, label in zip(LEDGER_LINES, concurrent):
            print(f"{label:8} {line}")
        print(f"\nsequential: {t_sequential:.1f}s   concurrent: {t_concurrent:.1f}s")
        print("same labels both ways:", sequential == list(concurrent))

        print("\nAsync streaming:")
        async with client.messages.stream(
            model=MODEL,
            max_tokens=200,
            messages=[{"role": "user", "content": "Define working capital in one sentence."}],
        ) as stream:
            async for text in stream.text_stream:
                print(text, end="", flush=True)
            final = await stream.get_final_message()
        print(f"\n[{final.usage.output_tokens} output tokens]")


def demo_async() -> None:
    asyncio.run(demo_async_main())


# --------------------------------------------------------------------------
# 8. Errors, retries and timeouts
# --------------------------------------------------------------------------


def demo_errors() -> None:
    heading("8. Errors, retries and timeouts")
    hello = [{"role": "user", "content": "Hello"}]

    print("a) Wrong API key -> AuthenticationError (401)")
    bad_key_client = Anthropic(api_key="sk-ant-not-a-real-key", max_retries=0)
    try:
        bad_key_client.messages.create(model=MODEL, max_tokens=16, messages=hello)
    except anthropic.AuthenticationError as e:
        print("   caught:", type(e).__name__, "| status", e.status_code, "| type", e.type)
    except anthropic.APIStatusError as e:
        print("   caught a different status error:", e.status_code, e.type)

    print("\nb) Impossible timeout -> APITimeoutError")
    impatient = get_client().with_options(timeout=0.001, max_retries=0)
    try:
        impatient.messages.create(model=MODEL, max_tokens=16, messages=hello)
        print("   no timeout this time (very fast network)")
    except anthropic.APITimeoutError as e:
        # APITimeoutError is a subclass of APIConnectionError: catch it first.
        print("   caught:", type(e).__name__)
    except anthropic.APIConnectionError as e:
        print("   caught connection error:", type(e).__name__)

    print("\nc) Model ID that does not exist -> an APIStatusError subclass")
    try:
        get_client().with_options(max_retries=0).messages.create(
            model="claude-does-not-exist", max_tokens=16, messages=hello
        )
    except anthropic.APIStatusError as e:
        print("   class      :", type(e).__name__)
        print("   status_code:", e.status_code)
        print("   type       :", e.type)
        print("   api_message:", e.api_message)
        print("   request_id :", e.request_id)

    print("\nd) The full pattern: narrow classes first, broad ones last")
    try:
        message = get_client().messages.create(model=MODEL, max_tokens=64, messages=hello)
        print("   ok:", text_of(message))
    except anthropic.AuthenticationError:
        print("   API key rejected. Check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError as e:
        print("   Rate limited. Request ID:", e.request_id)
    except anthropic.APIConnectionError:
        print("   No response: network failure or timeout.")
    except anthropic.APIStatusError as e:
        print("   API error:", e.status_code, e.type, e.api_message, e.request_id)


# --------------------------------------------------------------------------
# 9. Tokens and cost
# --------------------------------------------------------------------------


def demo_cost() -> None:
    heading("9. Tokens and cost")
    client = get_client()
    messages = [
        {
            "role": "user",
            "content": "List three common causes of a negative price variance on raw materials.",
        }
    ]

    counted = client.messages.count_tokens(model=MODEL, messages=messages)
    print("count_tokens says  :", counted.input_tokens, "input tokens (nothing generated yet)")

    message = client.messages.create(model=MODEL, max_tokens=300, messages=messages)
    used_in, used_out = message.usage.input_tokens, message.usage.output_tokens
    print("the response says  :", used_in, "input /", used_out, "output")

    this_call = cost_usd(MODEL, used_in, used_out)
    if this_call is None:
        print(f"no price on file for {MODEL}: add it to PRICES")
    else:
        print(f"this call on {MODEL}: ${this_call:.6f}")

    print("\nThe same usage priced on each model:")
    for model in PRICES:
        print(f"  {model:20} ${cost_usd(model, used_in, used_out):.6f}")
    print("\n(Token counts differ slightly by model, so treat this as an estimate.)")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

DEMOS = {
    "first": demo_first,
    "anatomy": demo_anatomy,
    "system": demo_system,
    "multiturn": demo_multiturn,
    "stream": demo_stream,
    "async": demo_async,
    "errors": demo_errors,
    "cost": demo_cost,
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
