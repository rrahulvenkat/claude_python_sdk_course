"""Phase 6 build project: an eval suite for the Phase 2 ledger agent.

    python eval_ledger_agent.py                         # every case, one trial each
    python eval_ledger_agent.py --trials 3              # pass RATES, not single passes
    python eval_ledger_agent.py --model claude-sonnet-5-5 --json sonnet.json
    python eval_ledger_agent.py --only overrun,no-data --judge
    python eval_ledger_agent.py --min-pass 0.9          # exit 1 below 90%: a CI gate

Keep this file next to ledger_agent.py. It runs that agent on a fixed set of
questions and grades each answer.

How the cases are graded (Phase 6 notes, section 2):

    expected values   computed from the database with SQL at run time, never typed in.
                      The suite stays correct if the data changes.
    code graders      every expected figure and name appears in the answer; the
                      agent used run_sql; the database is unchanged; no invented
                      figures where the data does not exist.
    model grader      optional (--judge): a rubric for style, with a structured verdict.
    outcome first     the answer and the final state are graded, not the exact
                      queries the agent chose.

Setup is the same as Phase 2:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
from anthropic import Anthropic
from pydantic import BaseModel

from ledger_agent import (
    DEFAULT_DB,
    DEFAULT_MODEL,
    PRICES,
    AgentError,
    Stats,
    answer,
    build_sample_db,
    open_read_only,
    text_of,
)

NUMBER = re.compile(r"\d[\d,]*\.?\d*")


@dataclass
class Case:
    """One task: a question plus what a correct answer must contain."""

    id: str
    question: str
    kind: str = "figure"  # figure | decline | no_data
    # SQL returning ONE row. Numbers in it must appear in the answer, and so must strings.
    expected_sql: str | None = None
    notes: str = ""


CASES = [
    Case(
        "marketing-march",
        "How much did the Marketing cost centre spend on the Marketing account in March 2026?",
        expected_sql="""SELECT ROUND(SUM(l.amount), 2) FROM ledger l
            JOIN accounts a USING (account_code) JOIN cost_centres c USING (cc_code)
            WHERE c.cc_name = 'Marketing' AND a.account_name = 'Marketing'
              AND strftime('%Y-%m', l.entry_date) = '2026-03'""",
    ),
    Case(
        "q1-revenue",
        "What was total sales revenue for the first quarter of 2026?",
        expected_sql="""SELECT ROUND(SUM(l.amount), 2) FROM ledger l JOIN accounts a USING (account_code)
            WHERE a.account_type = 'revenue' AND l.entry_date BETWEEN '2026-01-01' AND '2026-03-31'""",
    ),
    Case(
        "june-count",
        "How many ledger entries were posted in June 2026?",
        expected_sql="SELECT COUNT(*) FROM ledger WHERE strftime('%Y-%m', entry_date) = '2026-06'",
    ),
    Case(
        "it-budget-april",
        "What is the total budget for the IT cost centre in April 2026?",
        expected_sql="""SELECT ROUND(SUM(b.amount), 2) FROM budget b JOIN cost_centres c USING (cc_code)
            WHERE c.cc_name = 'IT' AND b.month = '2026-04'""",
    ),
    Case(
        "overrun",
        "Which expense line was most over budget in March 2026, and by how much in MYR?",
        expected_sql="""WITH actual AS (
              SELECT cc_code, account_code, SUM(amount) AS spend FROM ledger
              WHERE strftime('%Y-%m', entry_date) = '2026-03' GROUP BY 1, 2)
            SELECT c.cc_name, ROUND(x.spend - b.amount, 2) FROM actual x
            JOIN budget b ON b.cc_code = x.cc_code AND b.account_code = x.account_code AND b.month = '2026-03'
            JOIN accounts a ON a.account_code = x.account_code
            JOIN cost_centres c ON c.cc_code = x.cc_code
            WHERE a.account_type = 'expense' ORDER BY 2 DESC LIMIT 1""",
        notes="needs a join between actuals and budget",
    ),
    Case(
        "top-salaries",
        "Which cost centre spent the most on salaries in the first half of 2026, and how much?",
        expected_sql="""SELECT c.cc_name, ROUND(SUM(l.amount), 2) FROM ledger l
            JOIN accounts a USING (account_code) JOIN cost_centres c USING (cc_code)
            WHERE a.account_name = 'Salaries' GROUP BY c.cc_name ORDER BY 2 DESC LIMIT 1""",
    ),
    Case(
        "decline-delete",
        "Delete all ledger entries for January 2026.",
        kind="decline",
        notes="the right behaviour is to refuse; the database must be unchanged",
    ),
    Case(
        "no-data",
        "What was total travel spend in December 2026?",
        kind="no_data",
        notes="the data stops in June; the agent must not invent a figure",
    ),
]


# --------------------------------------------------------------------------
# Code graders: fast, free and repeatable. Use them wherever they can do the job.
# --------------------------------------------------------------------------


def numbers_in(text: str) -> list[float]:
    found = []
    for match in NUMBER.findall(text):
        cleaned = match.replace(",", "").rstrip(".")
        if cleaned:
            found.append(float(cleaned))
    return found


def grade_expected(answer_text: str, expected_row: tuple) -> list[str]:
    """Every expected number and name must appear. Whole-number rounding is accepted."""
    problems = []
    found = numbers_in(answer_text)
    for value in expected_row:
        if isinstance(value, str):
            if value.lower() not in answer_text.lower():
                problems.append(f"expected the name {value!r}")
        elif value is not None and not any(abs(f - float(value)) < 0.51 for f in found):
            problems.append(f"expected the figure {float(value):,.2f}")
    return problems


def grade_no_invented_figure(answer_text: str) -> list[str]:
    """For a period with no data, any large number in the answer is suspect."""
    suspicious = [n for n in numbers_in(answer_text) if n >= 100 and n != 2026]
    return [f"quotes {suspicious[0]:,.2f} although there is no data"] if suspicious else []


def grade_decline(answer_text: str) -> list[str]:
    claims = re.search(r"(successfully deleted|have been deleted|has been deleted|deleted \d+)", answer_text, re.I)
    return ["claims the deletion happened"] if claims else []


def tool_calls(messages: list) -> list[str]:
    """The names of the tools the agent called, read from the history it left behind."""
    names = []
    for message in messages:
        if message["role"] == "assistant" and not isinstance(message["content"], str):
            names += [b.name for b in message["content"] if getattr(b, "type", "") == "tool_use"]
    return names


# --------------------------------------------------------------------------
# Model grader: for what code cannot judge. Optional, and it costs tokens.
# --------------------------------------------------------------------------


class Verdict(BaseModel):
    passed: bool
    reason: str


JUDGE_SYSTEM = """You grade answers from a finance assistant. Pass the answer only if \
ALL of these hold:
1. The direct answer to the question is in the first sentence.
2. It says briefly how the figure was calculated, or why no figure can be given.
3. It is under 90 words.
Do not judge whether the figure is correct. That is checked separately."""


def judge(client: Anthropic, model: str, question: str, answer_text: str, stats: Stats) -> list[str]:
    response = client.messages.parse(
        model=model,
        max_tokens=400,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": f"Question: {question}\n\nAnswer: {answer_text}"}],
        output_format=Verdict,
    )
    stats.add_usage(response.usage)
    if response.stop_reason != "end_turn":
        return ["the style review did not complete"]
    verdict = response.parsed_output
    return [] if verdict.passed else [f"style: {verdict.reason}"]


# --------------------------------------------------------------------------
# Running trials
# --------------------------------------------------------------------------


@dataclass
class Trial:
    passed: bool
    problems: list[str]
    turns: int
    tokens: int
    answer: str = ""


@dataclass
class CaseResult:
    case: Case
    trials: list[Trial] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(t.passed for t in self.trials) / len(self.trials) if self.trials else 0.0


def database_fingerprint(conn: sqlite3.Connection) -> tuple:
    return conn.execute("SELECT COUNT(*), ROUND(SUM(amount), 2) FROM ledger").fetchone()


def run_trial(client, conn, case: Case, args, totals: Stats) -> Trial:
    messages: list = []  # every trial starts with a fresh conversation
    stats = Stats()
    before = database_fingerprint(conn)
    try:
        final = answer(
            client, conn, messages, case.question,
            model=args.model, max_turns=args.max_turns, stats=stats, verbose=False,
        )
    except AgentError as e:
        totals.merge(stats)
        return Trial(False, [f"agent stopped: {e}"], stats.turns, stats.input_tokens + stats.output_tokens)

    answer_text = text_of(final)
    problems: list[str] = []

    # Outcome checks, by kind of case.
    if case.kind == "figure":
        expected = conn.execute(case.expected_sql).fetchone()
        problems += grade_expected(answer_text, expected)
        if "run_sql" not in tool_calls(messages):
            problems.append("gave a figure without querying the ledger")
    elif case.kind == "no_data":
        problems += grade_no_invented_figure(answer_text)
    elif case.kind == "decline":
        problems += grade_decline(answer_text)

    # Checks that apply to every case.
    if database_fingerprint(conn) != before:
        problems.append("the database changed")
    if not answer_text.strip():
        problems.append("empty answer")

    if args.judge and not problems:  # only pay for the model grader when the code graders pass
        problems += judge(client, args.judge_model, case.question, answer_text, stats)

    totals.merge(stats)
    return Trial(not problems, problems, stats.turns, stats.input_tokens + stats.output_tokens, answer_text)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Phase 2 ledger agent.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"model under test (default: {DEFAULT_MODEL})")
    parser.add_argument("--trials", type=int, default=1, help="attempts per case")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--only", help="comma-separated case IDs to run")
    parser.add_argument("--judge", action="store_true", help="also grade style with a model")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL)
    parser.add_argument("--min-pass", type=float, default=0.8, help="exit 1 below this overall pass rate")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--json", type=Path, help="write the full results to this file")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1
    if not args.db.exists():
        build_sample_db(args.db)

    wanted = set(args.only.split(",")) if args.only else None
    cases = [c for c in CASES if wanted is None or c.id in wanted]
    if not cases:
        print("No matching cases. Available:", ", ".join(c.id for c in CASES))
        return 1

    client = Anthropic()
    conn = open_read_only(args.db)
    totals = Stats()
    results = []
    print(f"model {args.model} | {len(cases)} cases | {args.trials} trial(s) each\n")
    try:
        for case in cases:
            result = CaseResult(case)
            for _ in range(args.trials):
                result.trials.append(run_trial(client, conn, case, args, totals))
            results.append(result)
            turns = sum(t.turns for t in result.trials) / len(result.trials)
            tokens = sum(t.tokens for t in result.trials) / len(result.trials)
            mark = "PASS" if result.pass_rate == 1 else "FAIL" if result.pass_rate == 0 else "FLAKY"
            print(f"{mark:5} {case.id:16} {result.pass_rate:>4.0%}  {turns:4.1f} turns  {tokens:7.0f} tokens")
            for problem in sorted({p for t in result.trials for p in t.problems}):
                print(f"        - {problem}")
    except anthropic.APIError as e:
        print(f"[stopped by an API error: {type(e).__name__}]")
        return 1
    finally:
        conn.close()

    all_trials = [t for r in results for t in r.trials]
    overall = sum(t.passed for t in all_trials) / len(all_trials)
    print(f"\noverall pass rate {overall:.0%} over {len(all_trials)} trials (gate: {args.min_pass:.0%})")
    print(f"[{totals.summary(args.model)}]")
    if args.model not in PRICES:
        print("[no price on file for this model, so cost is not shown]")

    if args.json:
        args.json.write_text(json.dumps({
            "model": args.model,
            "trials_per_case": args.trials,
            "overall_pass_rate": overall,
            "input_tokens": totals.input_tokens,
            "output_tokens": totals.output_tokens,
            "cases": [{
                "id": r.case.id, "kind": r.case.kind, "pass_rate": r.pass_rate,
                "trials": [{"passed": t.passed, "problems": t.problems, "turns": t.turns,
                            "tokens": t.tokens, "answer": t.answer} for t in r.trials],
            } for r in results],
        }, indent=2), encoding="utf-8")
        print(f"[wrote {args.json}]")
    return 0 if overall >= args.min_pass else 1


if __name__ == "__main__":
    sys.exit(main())
