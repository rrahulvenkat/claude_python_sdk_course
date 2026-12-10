"""Phase 3 build project: variance commentary as validated JSON.

    python variance_commentary.py
    python variance_commentary.py --csv my_variances.csv --period "April 2026"
    python variance_commentary.py --effort high --model claude-sonnet-5-5 --json report.json

The division of labour is the point of this project:

    Python  computes every number: variance, percentage, direction, materiality.
    Claude  writes the words: a headline, likely drivers and a question per line.
    Python  validates the reply: schema, line IDs, and any number Claude wrote.

Phase 3 features used (notes sections in brackets):
    - structured outputs with a Pydantic schema            [2]
    - effort, with thinking left on its adaptive default   [3]
    - an explicit prompt-cache breakpoint on the system prompt [4]
    - stop_reason handling, with one retry on max_tokens   [2]

CSV format, if you bring your own (header row required):
    cost_centre,account,account_type,budget,actual
    Marketing,Marketing,expense,25000,47500

Setup is the same as Phase 1:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anthropic
from anthropic import Anthropic
from pydantic import BaseModel, ValidationError

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:  # converts a Pydantic model into the schema form the API accepts
    from anthropic import transform_schema
except ImportError:  # older SDK: do the one change that is always required ourselves
    transform_schema = None

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")

# USD per million tokens: (input, output, cache-read multiplier on the input price).
# From https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-10.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.05),
    "claude-opus-5-5": (4.00, 20.00, 0.05),
    "claude-fable-5-2": (8.00, 40.00, 0.025),
}
CACHE_WRITE_5M = 1.25  # a 5-minute cache write costs 1.25x the input price

# This prompt is deliberately long and never changes, so it is worth caching.
STYLE_GUIDE = """You write variance commentary for a monthly management pack. \
Your readers are cost centre owners and the finance director. They are busy, \
numerate and not accountants.

What you are given
Each line has an ID, a cost centre, an account, the account type, the budget, \
the actual, the variance in MYR, the variance as a percentage of budget, and a \
direction that finance has already worked out. Every number is final. You must \
not recalculate, round differently or restate any figure in a way that changes it.

What to write for each line
- headline: one sentence, under 25 words, that says what happened in plain \
English. Lead with the cost centre and account. You may quote the variance \
amount or percentage exactly as given. Do not quote any other figure.
- likely_drivers: one to three short hypotheses about the cause. You do not know \
the cause, so phrase each as a possibility to check, starting with a word such \
as "Possible" or "May reflect". Never state a cause as fact.
- question_for_owner: the single most useful question the finance team should \
ask the cost centre owner to confirm the cause. It must be answerable from the \
owner's own records.
- confidence: how confident you are that your drivers cover the real cause. Use \
"low" unless the line description itself points to a cause.

What to write for the pack
- executive_summary: at most three sentences. Name the largest adverse variance \
and the largest favourable variance by cost centre and account. Do not add up \
figures or state a net total, because you were not given one.

House style
- Use "adverse" and "favourable", never "bad", "good", "negative" or "positive".
- An expense above budget is adverse. Revenue above budget is favourable. The \
direction field already reflects this, so follow it.
- Write amounts as MYR with thousands separators, for example MYR 22,500.00.
- No exclamation marks, no rhetorical questions, no advice about what the \
business should do. Describe and ask. Decisions belong to the reader.
- If a line has no plausible driver from the information given, say so in one \
driver: "No driver is evident from the ledger description."

Account notes
- Salaries move with headcount, overtime, bonuses and the timing of joiners and \
leavers.
- Rent is contractual. A variance usually means a rent review, a new lease, a \
service charge reconciliation or a posting in the wrong period.
- Marketing moves with campaigns, agency fees and event timing. Spend is often \
committed in one month and invoiced in another.
- Travel moves with trip volume, advance bookings and fare changes.
- Software subscriptions move with seat counts, annual renewals posted in one \
month and new tools bought outside the budget.
- Cost of goods sold moves with sales volume, input prices, mix and stock \
adjustments.
- Sales revenue moves with volume, price, mix and the timing of invoices around \
month end.

Return one entry in lines for every line ID you were given, and no others."""


# --------------------------------------------------------------------------
# Step 1: Python computes the numbers
# --------------------------------------------------------------------------

SAMPLE_ROWS = [  # March 2026, MYR
    ("Sales", "Sales revenue", "revenue", 420_000, 436_800),
    ("Operations", "Cost of goods sold", "expense", 180_000, 197_316),
    ("Sales", "Salaries", "expense", 60_000, 58_900),
    ("Marketing", "Marketing", "expense", 25_000, 47_500),
    ("Operations", "Rent", "expense", 22_000, 22_000),
    ("Sales", "Travel", "expense", 12_000, 9_150),
    ("IT", "Software subscriptions", "expense", 18_000, 24_300),
    ("Finance", "Travel", "expense", 1_500, 1_620),
]


@dataclass
class Line:
    line_id: str
    cost_centre: str
    account: str
    account_type: str  # "revenue" or "expense"
    budget: float
    actual: float

    @property
    def variance(self) -> float:
        return round(self.actual - self.budget, 2)

    @property
    def pct(self) -> float:
        return round(100 * self.variance / self.budget, 1) if self.budget else 0.0

    @property
    def direction(self) -> str:
        if self.variance == 0:
            return "on budget"
        over = self.variance > 0
        favourable = over if self.account_type == "revenue" else not over
        return "favourable" if favourable else "adverse"

    def is_material(self, min_amount: float, min_pct: float) -> bool:
        return abs(self.variance) >= min_amount and abs(self.pct) >= min_pct


def load_lines(path: Path | None) -> list[Line]:
    if path is None:
        rows = SAMPLE_ROWS
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [
                (r["cost_centre"], r["account"], r["account_type"].strip().lower(),
                 float(r["budget"]), float(r["actual"]))
                for r in csv.DictReader(handle)
            ]
    lines = []
    for number, (cc, account, kind, budget, actual) in enumerate(rows, start=1):
        if kind not in ("revenue", "expense"):
            raise ValueError(f"row {number}: account_type must be revenue or expense, got {kind!r}")
        lines.append(Line(f"L{number:02d}", cc, account, kind, float(budget), float(actual)))
    return lines


# --------------------------------------------------------------------------
# Step 2: Claude writes the words, in a shape we define
# --------------------------------------------------------------------------


class LineCommentary(BaseModel):
    line_id: str
    headline: str
    likely_drivers: list[str]
    question_for_owner: str
    confidence: Literal["low", "medium", "high"]


class VarianceReport(BaseModel):
    executive_summary: str
    lines: list[LineCommentary]


def close_objects(schema):
    """Fallback for SDKs without transform_schema: every object must forbid extra keys."""
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            schema["additionalProperties"] = False
        for value in schema.values():
            close_objects(value)
    elif isinstance(schema, list):
        for item in schema:
            close_objects(item)
    return schema


def report_schema() -> dict:
    if transform_schema is not None:
        return transform_schema(VarianceReport)
    return close_objects(VarianceReport.model_json_schema())


def build_prompt(period: str, lines: list[Line]) -> str:
    rows = [
        f"{l.line_id} | {l.cost_centre} | {l.account} | {l.account_type} | "
        f"budget MYR {l.budget:,.2f} | actual MYR {l.actual:,.2f} | "
        f"variance MYR {l.variance:,.2f} | {l.pct:+.1f}% | {l.direction}"
        for l in lines
    ]
    return (
        f"Period: {period}\n"
        "Write commentary for these material variances.\n\n"
        "line_id | cost centre | account | type | budget | actual | variance | % | direction\n"
        + "\n".join(rows)
    )


def request_report(client: Anthropic, *, model: str, effort: str, prompt: str, max_tokens: int):
    """One API call. Returns the raw response so the caller can inspect stop_reason and usage."""
    return client.messages.create(
        model=model,
        max_tokens=max_tokens,  # covers thinking as well as the JSON
        system=[
            {
                "type": "text",
                "text": STYLE_GUIDE,
                # Explicit breakpoint: everything up to here is cached for 5 minutes.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        output_config={
            "effort": effort,
            "format": {"type": "json_schema", "schema": report_schema()},
        },
        messages=[{"role": "user", "content": prompt}],
    )


def generate(client: Anthropic, *, model: str, effort: str, prompt: str):
    """Call the API, handle the stop reasons, and return (VarianceReport, usages)."""
    usages = []
    max_tokens = 4000
    for attempt in (1, 2):
        response = request_report(
            client, model=model, effort=effort, prompt=prompt, max_tokens=max_tokens
        )
        usages.append(response.usage)

        if response.stop_reason == "end_turn":
            text = "".join(b.text for b in response.content if b.type == "text")
            return VarianceReport.model_validate_json(text), usages
        if response.stop_reason == "max_tokens" and attempt == 1:
            max_tokens *= 3  # the JSON was cut off: retry once with more room
            print(f"[reply cut off at max_tokens, retrying with {max_tokens}]")
            continue
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined the request, so there is no report to parse.")
        raise RuntimeError(f"Unexpected stop_reason {response.stop_reason!r}.")
    raise RuntimeError("The reply was cut off twice. Send fewer lines per request.")


# --------------------------------------------------------------------------
# Step 3: Python checks what came back. A schema guarantees shape, not truth.
# --------------------------------------------------------------------------

NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def allowed_numbers(lines: list[Line]) -> set[str]:
    """Every figure we sent, in the forms Claude might reasonably write it."""
    allowed = set()
    for line in lines:
        for value in (line.budget, line.actual, abs(line.variance)):
            allowed.add(f"{value:.2f}")
            allowed.add(f"{value:.0f}")
        allowed.add(f"{abs(line.pct):.1f}")
        allowed.add(f"{abs(line.pct):.0f}")
    return allowed


def check_report(report: VarianceReport, lines: list[Line]) -> list[str]:
    problems = []
    sent = {line.line_id for line in lines}
    seen = [entry.line_id for entry in report.lines]

    for missing in sorted(sent - set(seen)):
        problems.append(f"{missing}: no commentary returned")
    for extra in sorted(set(seen) - sent):
        problems.append(f"{extra}: commentary for a line that was never sent")
    for duplicate in sorted({i for i in seen if seen.count(i) > 1}):
        problems.append(f"{duplicate}: commentary returned more than once")

    allowed = allowed_numbers(lines)
    texts = [("summary", report.executive_summary)]
    for entry in report.lines:
        texts.append((entry.line_id, " ".join([entry.headline, *entry.likely_drivers])))
        if not 1 <= len(entry.likely_drivers) <= 3:
            problems.append(f"{entry.line_id}: expected 1 to 3 drivers, got {len(entry.likely_drivers)}")
    for where, text in texts:
        for found in NUMBER.findall(text):
            digits = found.replace(",", "").rstrip(".")
            if len(digits.replace(".", "")) < 3:
                continue  # ignore small numbers such as "2 joiners" or a year suffix
            normalised = {digits, f"{float(digits):.2f}", f"{float(digits):.0f}", f"{float(digits):.1f}"}
            if not normalised & allowed:
                problems.append(f"{where}: quotes {found}, which is not a figure we supplied")
    return problems


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def cost_usd(model: str, usages) -> float | None:
    if model not in PRICES:
        return None
    p_in, p_out, read_mult = PRICES[model]
    total = 0.0
    for usage in usages:
        written = getattr(usage, "cache_creation_input_tokens", 0) or 0
        read = getattr(usage, "cache_read_input_tokens", 0) or 0
        total += (
            usage.input_tokens * p_in
            + written * p_in * CACHE_WRITE_5M
            + read * p_in * read_mult
            + usage.output_tokens * p_out
        ) / 1_000_000
    return total


def print_report(period: str, report: VarianceReport, lines: list[Line]) -> None:
    by_id = {line.line_id: line for line in lines}
    print(f"\nVARIANCE COMMENTARY - {period}")
    print("-" * 72)
    print(report.executive_summary)
    for entry in report.lines:
        line = by_id.get(entry.line_id)
        if line is None:
            continue
        # The figures printed here come from Python, never from Claude's text.
        print(f"\n{line.cost_centre} / {line.account}  [{line.direction}]")
        print(
            f"  budget MYR {line.budget:,.2f} | actual MYR {line.actual:,.2f} | "
            f"variance MYR {line.variance:,.2f} ({line.pct:+.1f}%)"
        )
        print(f"  {entry.headline}")
        for driver in entry.likely_drivers:
            print(f"    - {driver}")
        print(f"  Ask: {entry.question_for_owner}  (confidence: {entry.confidence})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate validated variance commentary.")
    parser.add_argument("--csv", type=Path, help="your own lines; omit to use the built-in sample")
    parser.add_argument("--period", default="March 2026")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--min-amount", type=float, default=5000, help="materiality threshold in MYR")
    parser.add_argument("--min-pct", type=float, default=5.0, help="materiality threshold in percent")
    parser.add_argument("--json", type=Path, help="also write the report to this JSON file")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1

    lines = load_lines(args.csv)
    material = [l for l in lines if l.is_material(args.min_amount, args.min_pct)]
    print(f"{len(lines)} lines loaded, {len(material)} material "
          f"(at least MYR {args.min_amount:,.0f} and {args.min_pct}%)")
    if not material:
        print("Nothing to comment on.")
        return 0

    client = Anthropic()
    try:
        report, usages = generate(
            client, model=args.model, effort=args.effort, prompt=build_prompt(args.period, material)
        )
    except ValidationError as e:
        print(f"[the reply did not match the schema: {e.error_count()} errors]")
        return 1
    except RuntimeError as e:
        print(f"[stopped: {e}]")
        return 1
    except anthropic.APIConnectionError:
        print("[no response: network failure or timeout. Try again.]")
        return 1
    except anthropic.APIStatusError as e:
        print(f"[API error {e.status_code} {e.type}: {e.api_message} | request {e.request_id}]")
        return 1

    print_report(args.period, report, material)

    problems = check_report(report, material)
    print("\nCHECKS")
    if problems:
        for problem in problems:
            print(f"  WARNING {problem}")
    else:
        print("  every line has commentary, and no unsupplied figures were quoted")

    last = usages[-1]
    written = getattr(last, "cache_creation_input_tokens", 0) or 0
    read = getattr(last, "cache_read_input_tokens", 0) or 0
    print(
        f"\n[cache_write {written} | cache_read {read} | uncached in {last.input_tokens} "
        f"| out {last.output_tokens}", end=""
    )
    cost = cost_usd(args.model, usages)
    print(f" | ${cost:.6f}]" if cost is not None else "]")
    if not written and not read:
        print("[nothing was cached: the system prompt is under this model's minimum]")
    elif read:
        print("[cache hit: the system prompt was read from the cache]")
    else:
        print("[run it again within 5 minutes to see cache_read replace cache_write]")

    if args.json:
        payload = {
            "period": args.period,
            "model": args.model,
            "report": report.model_dump(),
            "figures": {
                l.line_id: {
                    "cost_centre": l.cost_centre, "account": l.account, "budget": l.budget,
                    "actual": l.actual, "variance": l.variance, "pct": l.pct, "direction": l.direction,
                }
                for l in material
            },
            "check_warnings": problems,
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[wrote {args.json}]")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
