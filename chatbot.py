"""Phase 1 build project: a streaming CLI chatbot with history and per-turn cost.

    python chatbot.py
    python chatbot.py --model claude-sonnet-5-5 --system "You are a terse FP&A analyst."

Commands inside the chat:
    /reset            clear the conversation
    /system <text>    replace the system prompt for the turns that follow
    /cost             show running token and cost totals
    /history          show how many messages are in the history
    /help             show this list
    /quit             exit

Setup:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.

What this file practises from the Phase 1 notes:
    - one reusable client                     (section 1)
    - model / max_tokens / messages / system  (sections 2 and 4)
    - stop_reason checks                      (section 3)
    - history you carry yourself              (section 5)
    - streaming with the stream() helper      (section 6)
    - catching errors narrow-to-broad         (section 8)
    - usage and cost per turn                 (section 9)
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import anthropic
from anthropic import Anthropic

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:  # a connection that drops mid-stream raises this, outside anthropic.APIError
    import httpx2

    TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (httpx2.TransportError,)
except ImportError:
    TRANSPORT_ERRORS = ()

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
DEFAULT_SYSTEM = "You are a helpful, concise assistant."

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

COMMANDS = """Commands:
  /reset            clear the conversation
  /system <text>    replace the system prompt for the turns that follow
  /cost             show running token and cost totals
  /history          show how many messages are in the history
  /help             show this list
  /quit             exit"""


@dataclass
class Totals:
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0

    def add(self, input_tokens: int, output_tokens: int, cost: float | None) -> None:
        self.turns += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost += cost or 0.0

    def summary(self) -> str:
        return (
            f"{self.turns} turns | {self.input_tokens} input tokens | "
            f"{self.output_tokens} output tokens | ${self.cost:.6f}"
        )


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Price one call. Returns None for a model missing from PRICES."""
    if model not in PRICES:
        return None
    p_in, p_out = PRICES[model]
    if model == "claude-haiku-5-5" and input_tokens > HAIKU_LONG_PROMPT_TOKENS:
        p_in, p_out = HAIKU_LONG_PROMPT_PRICES
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


def stream_reply(client: Anthropic, *, model: str, system: str, history: list, max_tokens: int):
    """Send the whole history, print the reply as it arrives, return the final Message."""
    request = {"model": model, "max_tokens": max_tokens, "messages": history}
    if system:
        request["system"] = system

    with client.messages.stream(**request) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
        final = stream.get_final_message()
    print()
    return final


def run_command(line: str, state: dict, history: list, totals: Totals) -> bool:
    """Handle a /command. Returns False when the chat should end."""
    command, _, argument = line.partition(" ")
    argument = argument.strip()

    match command:
        case "/quit" | "/exit":
            return False
        case "/reset":
            history.clear()
            print("[conversation cleared]")
        case "/system":
            if argument:
                state["system"] = argument
                print("[system prompt replaced]")
            else:
                print(f"[current system prompt: {state['system']!r}]")
        case "/cost":
            print(f"[{totals.summary()}]")
        case "/history":
            print(f"[{len(history)} messages in history]")
        case "/help":
            print(COMMANDS)
        case _:
            print(f"[unknown command {command}. Try /help]")
    return True


def chat(model: str, system: str, max_tokens: int) -> int:
    client = Anthropic()  # one client for the whole session
    history: list = []  # the API is stateless: this list IS the conversation
    totals = Totals()
    state = {"system": system}

    print(f"Chatting with {model}. Type /help for commands, /quit to exit.")

    while True:
        try:
            user_text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_text:
            continue
        if user_text.startswith("/"):
            if not run_command(user_text, state, history, totals):
                break
            continue

        history.append({"role": "user", "content": user_text})
        print("claude> ", end="", flush=True)

        try:
            final = stream_reply(
                client,
                model=model,
                system=state["system"],
                history=history,
                max_tokens=max_tokens,
            )
        except KeyboardInterrupt:
            history.pop()
            print("\n[interrupted: that turn was discarded]")
            continue
        except anthropic.AuthenticationError:
            print("\n[API key rejected. Check ANTHROPIC_API_KEY and restart.]")
            return 1
        except anthropic.RateLimitError as e:
            history.pop()
            print(f"\n[rate limited after the SDK's retries. Request ID: {e.request_id}]")
            continue
        except anthropic.APIConnectionError:
            history.pop()
            print("\n[no response: network failure or timeout. Try again.]")
            continue
        except anthropic.APIStatusError as e:
            history.pop()
            print(f"\n[API error {e.status_code} {e.type}: {e.api_message} | request {e.request_id}]")
            continue
        except TRANSPORT_ERRORS:
            history.pop()
            print("\n[connection dropped mid-stream: that turn was discarded]")
            continue

        usage = final.usage
        turn_cost = cost_usd(model, usage.input_tokens, usage.output_tokens)
        totals.add(usage.input_tokens, usage.output_tokens, turn_cost)

        if final.stop_reason == "refusal" or not final.content:
            # Nothing usable to keep: drop the user turn so the history stays valid.
            history.pop()
            print("[Claude declined this request. The turn was not added to the history.]")
        else:
            # Keep the content blocks unchanged, not just the text.
            history.append({"role": "assistant", "content": final.content})
            if final.stop_reason == "max_tokens":
                print("[reply cut off at max_tokens. Say 'continue' or restart with a higher --max-tokens.]")
            elif final.stop_reason == "model_context_window_exceeded":
                print("[context window is full. Use /reset to start a fresh conversation.]")

        price = "cost n/a" if turn_cost is None else f"${turn_cost:.6f}"
        print(
            f"[in {usage.input_tokens} | out {usage.output_tokens} | {price} "
            f"| session ${totals.cost:.6f}]"
        )

    print(f"Session total: {totals.summary()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Streaming CLI chatbot on the Claude API.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="system prompt")
    parser.add_argument("--max-tokens", type=int, default=2048, help="output cap per reply")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1

    return chat(args.model, args.system, args.max_tokens)


if __name__ == "__main__":
    sys.exit(main())
