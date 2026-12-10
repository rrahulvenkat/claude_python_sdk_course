"""Phase 6: a small production wrapper for Claude API calls.

    python production_kit.py demo            # three tagged calls, then a summary
    python production_kit.py report          # summarise llm_calls.jsonl
    python production_kit.py report my.jsonl

Use it from your own code:

    from production_kit import LLM, BudgetExceeded

    llm = LLM(budget_usd=2.00, fallback_models=["claude-sonnet-5-5"])
    message = llm.create(
        tag="variance-commentary",           # which feature this call belongs to
        model="claude-haiku-5-5",
        max_tokens=1000,
        messages=[{"role": "user", "content": "..."}],
    )

What LLM.create() adds to client.messages.create() (Phase 6 notes, sections 3 to 6):

    logging    one JSON line per attempt: request ID, model, tokens (including the
               cache fields), cost, latency, stop reason, error type, feature tag
    budget     refuses to call once the instance has spent its budget
    fallback   if a model is overloaded after the SDK's own retries, or refuses,
               the next model in fallback_models is tried

It deliberately does NOT add its own retry loop: the SDK already retries 429s,
timeouts and 5xx errors, and stacking loops multiplies the load.

Setup is the same as Phase 1:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from anthropic import Anthropic

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# USD per million tokens: (input, output, cache-read multiplier on the input price).
# From https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-10.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.05),
    "claude-opus-5-5": (4.00, 20.00, 0.05),
    "claude-fable-5-2": (8.00, 40.00, 0.025),
}
CACHE_WRITE_5M = 1.25


class BudgetExceeded(RuntimeError):
    """Raised before a call when the instance's spend has reached its budget."""


def cost_usd(model: str, usage) -> float:
    """Price one response, including cache writes and reads. Unknown models cost 0 here."""
    if model not in PRICES or usage is None:
        return 0.0
    p_in, p_out, read_mult = PRICES[model]
    written = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    return (
        usage.input_tokens * p_in
        + written * p_in * CACHE_WRITE_5M
        + read * p_in * read_mult
        + usage.output_tokens * p_out
    ) / 1_000_000


class LLM:
    """messages.create() with logging, a spend cap and model fallback."""

    def __init__(
        self,
        client: Anthropic | None = None,
        *,
        log_path: str | Path = "llm_calls.jsonl",
        budget_usd: float | None = None,
        fallback_models: list[str] | tuple[str, ...] = (),
    ) -> None:
        self.client = client or Anthropic()
        self.log_path = Path(log_path)
        self.budget_usd = budget_usd
        self.fallback_models = list(fallback_models)
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    # -- the one public method -------------------------------------------------

    def create(self, *, tag: str, model: str, **kwargs):
        """Call the API. Returns the Message, which may still be a refusal: check stop_reason."""
        candidates = [model, *self.fallback_models]
        message = None
        for attempt, candidate in enumerate(candidates, start=1):
            is_last = attempt == len(candidates)
            if self.budget_usd is not None and self.spent_usd >= self.budget_usd:
                raise BudgetExceeded(
                    f"spent ${self.spent_usd:.4f} of a ${self.budget_usd:.4f} budget"
                )

            started = time.perf_counter()
            try:
                message = self.client.messages.create(model=candidate, **kwargs)
            except anthropic.InternalServerError as e:
                # Any 5xx, including 529 overloaded, AFTER the SDK's own retries.
                self._log(tag, candidate, attempt, started, error=e)
                if is_last:
                    raise
                continue  # try the next model
            except anthropic.APIError as e:
                # Bad request, auth, rate limit, connection: a fallback would not help.
                self._log(tag, candidate, attempt, started, error=e)
                raise

            self._log(tag, candidate, attempt, started, message=message)

            if message.stop_reason == "refusal" and not is_last:
                details = getattr(message, "stop_details", None)
                if getattr(details, "category", None) != "reasoning_extraction":
                    continue  # a different model may accept; that category needs a prompt fix
            return message
        return message

    # -- bookkeeping ----------------------------------------------------------

    def _log(self, tag, model, attempt, started, *, message=None, error=None) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tag": tag,
            "model": model,
            "attempt": attempt,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
        if message is not None:
            usage = message.usage
            cost = cost_usd(model, usage)
            record.update(
                request_id=getattr(message, "_request_id", None),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
                cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
                cost_usd=round(cost, 8),
                stop_reason=message.stop_reason,
            )
        else:
            cost = 0.0
            record.update(
                request_id=getattr(error, "request_id", None),
                error=type(error).__name__,
                status=getattr(error, "status_code", None),
            )
        with self._lock:  # safe to share one LLM between threads
            self.spent_usd += cost
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------
# Reporting: turn the log into numbers a budget owner can read
# --------------------------------------------------------------------------


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def summarise(path: str | Path) -> dict[str, dict]:
    """Aggregate a JSONL log by feature tag."""
    groups: dict[str, dict] = defaultdict(
        lambda: {"calls": 0, "errors": 0, "refusals": 0, "truncated": 0, "input": 0,
                 "output": 0, "cache_read": 0, "cost": 0.0, "latency": []}
    )
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            g = groups[r["tag"]]
            g["calls"] += 1
            g["latency"].append(r.get("latency_ms", 0))
            if "error" in r:
                g["errors"] += 1
                continue
            g["refusals"] += r.get("stop_reason") == "refusal"
            g["truncated"] += r.get("stop_reason") == "max_tokens"
            g["input"] += r.get("input_tokens", 0) + r.get("cache_write_tokens", 0) + r.get("cache_read_tokens", 0)
            g["output"] += r.get("output_tokens", 0)
            g["cache_read"] += r.get("cache_read_tokens", 0)
            g["cost"] += r.get("cost_usd", 0.0)
    return groups


def print_report(path: str | Path) -> None:
    groups = summarise(path)
    if not groups:
        print("the log is empty")
        return
    header = f"{'tag':24} {'calls':>5} {'err':>4} {'refus':>5} {'trunc':>5} {'input':>9} {'output':>8} {'cache%':>6} {'p50ms':>6} {'p95ms':>6} {'cost $':>10}"
    print(header)
    print("-" * len(header))
    total = 0.0
    for tag, g in sorted(groups.items()):
        cache_share = 100 * g["cache_read"] / g["input"] if g["input"] else 0
        total += g["cost"]
        print(
            f"{tag[:24]:24} {g['calls']:>5} {g['errors']:>4} {g['refusals']:>5} {g['truncated']:>5} "
            f"{g['input']:>9} {g['output']:>8} {cache_share:>5.0f}% "
            f"{percentile(g['latency'], 0.5):>6.0f} {percentile(g['latency'], 0.95):>6.0f} {g['cost']:>10.6f}"
        )
    print("-" * len(header))
    print(f"{'total':24} {'':>61} {total:>10.6f}")


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------


def demo() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1
    log = Path("llm_calls.jsonl")
    llm = LLM(log_path=log, budget_usd=0.05, fallback_models=["claude-sonnet-5-5"])
    questions = [
        ("glossary", "Define 'accrual' in one sentence."),
        ("glossary", "Define 'prepayment' in one sentence."),
        ("classification", "Is a five-year software licence capex or opex? One word."),
    ]
    try:
        for tag, question in questions:
            message = llm.create(
                tag=tag,
                model=os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5"),
                max_tokens=200,
                messages=[{"role": "user", "content": question}],
            )
            if message.stop_reason == "refusal":
                print(f"[{tag}] refused")
                continue
            text = "".join(b.text for b in message.content if b.type == "text")
            print(f"[{tag}] {text.strip()}")
    except BudgetExceeded as e:
        print(f"[stopped: {e}]")
    except anthropic.APIError as e:
        print(f"[API error: {type(e).__name__}]")
        return 1
    print(f"\nspent ${llm.spent_usd:.6f}; log written to {log}\n")
    print_report(log)
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "demo":
        return demo()
    if len(argv) >= 2 and argv[1] == "report":
        path = Path(argv[2] if len(argv) > 2 else "llm_calls.jsonl")
        if not path.exists():
            print(f"{path} does not exist. Run the demo first.")
            return 1
        print_report(path)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
