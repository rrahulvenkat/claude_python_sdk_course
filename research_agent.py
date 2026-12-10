"""Phase 4 build project: a research agent with a planner, parallel workers and an evaluator.

    python research_agent.py "Who has to approve a MYR 30,000 laptop order, and is it capex?"
    python research_agent.py --docs ./my_policies "What is our hotel limit abroad?"
    python research_agent.py --web "What changed in IFRS 18 for the income statement?"

By default it researches a small built-in library of finance policies, so the
run is repeatable and costs nothing beyond tokens. --docs points it at your own
folder of .txt or .md files. --web gives the workers Anthropic's web search
tool instead (billed per search).

The shape (Phase 4 notes, sections 5 to 7):

    planner      one call, structured output: 1 to 4 self-contained sub-questions
    workers      one subagent per sub-question, in parallel, each with its own
                 history and tools. Only its findings come back.
    synthesiser  one call that sees the findings, not the workers' tool calls
    evaluator    a code check on the citations, then a rubric-based review,
                 with up to two revisions

Setup is the same as Phase 1:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import anthropic
from anthropic import AsyncAnthropic
from pydantic import BaseModel

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")  # workers
STRONG_MODEL = os.environ.get("CLAUDE_STRONG_MODEL", MODEL)  # planner, synthesiser, evaluator

MAX_SUBQUESTIONS = 4
MAX_WORKER_TURNS = 6
MAX_REVISIONS = 2
CONCURRENCY = 4

# USD per million tokens (input, output). Standard rates from
# https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-10.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
}

# --------------------------------------------------------------------------
# The library the workers search. Invented sample policies.
# --------------------------------------------------------------------------

BUILT_IN_DOCS = {
    "travel-policy": (
        "Travel policy",
        "Economy class is required for flights under six hours. Business class may be "
        "booked for flights of six hours or more with approval from the head of department.\n\n"
        "The hotel limit is MYR 450 per night in Malaysia and USD 220 per night abroad. "
        "Exceptions must be approved in writing by the cost centre owner before the trip.\n\n"
        "Meals are reimbursed up to MYR 120 per day with receipts. Travel must be booked "
        "through the approved agent at least 14 days ahead where possible.",
    ),
    "capitalisation-policy": (
        "Capitalisation policy",
        "An item is capitalised when it costs MYR 5,000 or more and has a useful life of "
        "more than one year. Items below the threshold are expensed, even if long-lived.\n\n"
        "Laptops and other portable computers are capitalised only when a single unit costs "
        "MYR 5,000 or more. A bulk order is assessed per unit, not on the order total.\n\n"
        "Repairs and maintenance are expensed. An overhaul is capitalised only if it extends "
        "the asset's useful life or increases its capacity. Software licences of one year or "
        "less are expensed.",
    ),
    "procurement-policy": (
        "Procurement policy",
        "A purchase order is required for any purchase of MYR 2,000 or more. Purchases of "
        "MYR 20,000 or more need three written quotes, kept with the purchase order.\n\n"
        "Orders must not be split to stay under a threshold. The approver is set by the "
        "delegation of authority, based on the total order value.\n\n"
        "New suppliers must be registered by the finance team before the first order.",
    ),
    "delegation-of-authority": (
        "Delegation of authority",
        "Approval limits apply to the total value of a commitment. A cost centre owner may "
        "approve up to MYR 10,000. A head of department may approve up to MYR 50,000.\n\n"
        "The chief financial officer may approve up to MYR 250,000. Anything above "
        "MYR 250,000 requires board approval.\n\n"
        "An approver may not approve their own expense claim or a purchase they requested.",
    ),
    "expense-claims": (
        "Expense claims policy",
        "Claims must be submitted within 30 days of the expense, with itemised receipts. "
        "Claims without receipts are rejected unless the cost centre owner signs a waiver.\n\n"
        "The corporate card must be used where it is accepted. Personal items, fines and "
        "alcohol without a client present are not reimbursable.\n\n"
        "Mileage is reimbursed at MYR 0.80 per kilometre for the first 500 km each month.",
    ),
    "month-end-close": (
        "Month-end close calendar",
        "The ledger cut-off for supplier invoices is working day 2. Accruals are posted by "
        "working day 3 and reverse on the first working day of the following month.\n\n"
        "Bank and intercompany reconciliations are completed by working day 5. Variance "
        "commentary is due from cost centre owners on working day 6.\n\n"
        "The management pack is issued on working day 8 after review by the controller.",
    ),
}


def load_docs(folder: Path | None) -> dict[str, tuple[str, str]]:
    if folder is None:
        return BUILT_IN_DOCS
    docs = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in (".txt", ".md"):
            docs[path.stem.lower().replace(" ", "-")] = (path.stem, path.read_text(encoding="utf-8"))
    if not docs:
        raise SystemExit(f"No .txt or .md files found in {folder}")
    return docs


STOPWORDS = set("a an and are as at be by for from in is it of on or that the to what who with".split())


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def search_docs(docs: dict, query: str) -> str:
    """Keyword search over paragraphs. Simple on purpose: the pattern is the lesson."""
    terms = set(words(query))
    scored = []
    for doc_id, (title, text) in docs.items():
        for paragraph in text.split("\n\n"):
            score = sum(1 for w in words(paragraph + " " + title) if w in terms)
            if score:
                scored.append((score, doc_id, title, paragraph.strip()))
    scored.sort(key=lambda item: -item[0])
    hits = [{"doc_id": d, "title": t, "passage": p} for _, d, t, p in scored[:3]]
    return json.dumps({"hits": hits, "note": "Cite passages as [doc_id]."})


def read_doc(docs: dict, doc_id: str) -> str:
    if doc_id not in docs:
        raise ValueError(f"Unknown doc_id {doc_id!r}. Available: {', '.join(docs)}.")
    title, text = docs[doc_id]
    return json.dumps({"doc_id": doc_id, "title": title, "text": text})


DOC_TOOLS = [
    {
        "name": "search_docs",
        "description": (
            "Searches the policy library by keyword and returns up to three matching "
            "passages, each with its doc_id and title. Use it first for every question. "
            "Search with the key nouns, for example 'hotel limit abroad'. It returns "
            "passages only, so use read_doc when you need a whole policy."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Key words to look for"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_doc",
        "description": (
            "Returns the full text of one policy document by its doc_id, as given in "
            "search_docs results. Use it when a passage is not enough to answer."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string", "description": "A doc_id from search_docs"}},
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
]
WEB_TOOLS = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 4}]


# --------------------------------------------------------------------------
# Prompts and schemas
# --------------------------------------------------------------------------


class SubQuestion(BaseModel):
    title: str
    task: str  # the complete brief for one worker


class Plan(BaseModel):
    sub_questions: list[SubQuestion]


class Review(BaseModel):
    passed: bool
    issues: list[str]


PLANNER_SYSTEM = f"""You plan research for a finance team. Break the question into \
independent sub-questions, one per researcher. Use 1 for a simple lookup and never \
more than {MAX_SUBQUESTIONS}. Do not create sub-questions that overlap.

Each task must stand alone, because the researcher sees nothing else. State:
- the objective in one sentence
- the specific facts to find, such as limits, thresholds or named approvers
- the output: bullet points, each ending with its source in square brackets
- what to leave out"""

WORKER_SYSTEM_DOCS = """You are a researcher with access to a policy library. Answer \
only from what the tools return. Quote limits and thresholds exactly. End every \
bullet with its source as [doc_id]. If the library does not cover something, say so \
plainly instead of guessing. Reply with at most six bullets."""

WORKER_SYSTEM_WEB = """You are a researcher with web search. Prefer primary and \
official sources. Quote figures exactly. End every bullet with its source URL in \
square brackets. If you cannot find something, say so plainly. At most six bullets."""

SYNTH_SYSTEM = """You write the final answer for a finance team from researchers' \
findings. Use only the findings. Keep every source marker in square brackets next to \
the claim it supports. Lead with the direct answer, then the reasoning. If the \
findings leave part of the question open, say which part. Under 180 words."""

REVIEW_SYSTEM = """You review an answer against the researchers' findings. Pass it \
only if ALL of these hold:
1. It answers the question that was asked.
2. Every factual claim is supported by the findings and carries a source in square brackets.
3. Every figure matches the findings exactly.
4. It does not add advice or facts that are not in the findings.
5. It says so when the findings leave part of the question unanswered.
List each failure as a separate issue and quote the offending text."""


# --------------------------------------------------------------------------
# Token accounting per role: the cost of a multi-agent design, made visible
# --------------------------------------------------------------------------


class Usage:
    def __init__(self) -> None:
        self.by_role: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))

    def add(self, role: str, model: str, usage) -> None:
        entry = self.by_role[role][model]
        entry[0] += usage.input_tokens
        entry[1] += usage.output_tokens
        entry[2] += 1

    def report(self) -> str:
        lines, grand_in, grand_out, grand_cost, priced = [], 0, 0, 0.0, True
        for role, models in self.by_role.items():
            for model, (tokens_in, tokens_out, calls) in models.items():
                grand_in += tokens_in
                grand_out += tokens_out
                if model in PRICES:
                    cost = (tokens_in * PRICES[model][0] + tokens_out * PRICES[model][1]) / 1_000_000
                    grand_cost += cost
                    money = f"${cost:.6f}"
                else:
                    priced, money = False, "n/a"
                lines.append(f"  {role:12} {calls:3} calls  in {tokens_in:7}  out {tokens_out:6}  {money}")
        total = f"${grand_cost:.6f}" if priced else "n/a"
        lines.append(f"  {'total':12} {'':9}  in {grand_in:7}  out {grand_out:6}  {total}")
        return "\n".join(lines)


def text_of(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


# --------------------------------------------------------------------------
# The four roles
# --------------------------------------------------------------------------


async def plan(client, question: str, usage: Usage) -> list[SubQuestion]:
    response = await client.messages.parse(
        model=STRONG_MODEL,
        max_tokens=2000,
        system=PLANNER_SYSTEM,
        messages=[{"role": "user", "content": question}],
        output_format=Plan,
    )
    usage.add("planner", STRONG_MODEL, response.usage)
    if response.stop_reason != "end_turn" or not response.parsed_output.sub_questions:
        # Fall back to a single worker on the original question.
        return [SubQuestion(title="Whole question", task=question)]
    return response.parsed_output.sub_questions[:MAX_SUBQUESTIONS]  # cap enforced in code


async def run_worker(client, number: int, task: str, docs: dict, usage: Usage,
                     limit: asyncio.Semaphore, *, web: bool) -> str:
    """One subagent: its own history, its own tools, its own loop."""
    handlers = {
        "search_docs": lambda query: search_docs(docs, query),
        "read_doc": lambda doc_id: read_doc(docs, doc_id),
    }
    messages = [{"role": "user", "content": task}]  # a fresh context
    for _ in range(MAX_WORKER_TURNS):
        async with limit:
            response = await client.messages.create(
                model=MODEL,
                max_tokens=1500,
                system=WORKER_SYSTEM_WEB if web else WORKER_SYSTEM_DOCS,
                tools=WEB_TOOLS if web else DOC_TOOLS,
                messages=messages,
            )
        usage.add("workers", MODEL, response.usage)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "pause_turn":
            continue  # a server tool paused: send the content back unchanged
        if response.stop_reason != "tool_use":
            return text_of(response) or "No findings."

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  worker {number}: {block.name}({json.dumps(block.input)})")
            try:
                content = handlers[block.name](**block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
            except Exception as exc:
                results.append({
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": f"{type(exc).__name__}: {exc}", "is_error": True,
                })
        messages.append({"role": "user", "content": results})
    return "No conclusion was reached within the turn limit."


async def synthesise(client, question: str, findings: str, usage: Usage, feedback: str = "") -> str:
    prompt = f"Question: {question}\n\nFindings:\n{findings}"
    if feedback:
        prompt += f"\n\nA reviewer rejected your previous answer for these reasons:\n{feedback}\nFix them all."
    response = await client.messages.create(
        model=STRONG_MODEL,
        max_tokens=1500,
        system=SYNTH_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    usage.add("synthesiser", STRONG_MODEL, response.usage)
    return text_of(response)


def check_citations(answer: str, docs: dict) -> list[str]:
    """Checks that code can do are done in code, before any model is asked."""
    cited = re.findall(r"\[([a-z0-9][a-z0-9-]*)\]", answer)
    problems = []
    if not cited:
        problems.append("The answer cites no sources. Every claim needs a [doc_id].")
    for doc_id in sorted(set(cited) - set(docs)):
        problems.append(f"[{doc_id}] is not a document in the library.")
    return problems


async def review(client, question: str, findings: str, answer: str, usage: Usage) -> Review:
    response = await client.messages.parse(
        model=STRONG_MODEL,
        max_tokens=1200,
        system=REVIEW_SYSTEM,  # a fresh context: the reviewer did not write the answer
        messages=[{
            "role": "user",
            "content": f"Question: {question}\n\nFindings:\n{findings}\n\nAnswer:\n{answer}",
        }],
        output_format=Review,
    )
    usage.add("evaluator", STRONG_MODEL, response.usage)
    if response.stop_reason != "end_turn":
        return Review(passed=False, issues=["The review did not complete."])
    return response.parsed_output


# --------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------


async def research(question: str, docs: dict, *, web: bool) -> tuple[str, list[str], Usage]:
    usage = Usage()
    limit = asyncio.Semaphore(CONCURRENCY)

    async with AsyncAnthropic() as client:
        print("PLAN")
        sub_questions = await plan(client, question, usage)
        for i, sub in enumerate(sub_questions, start=1):
            print(f"  {i}. {sub.title}")

        print("\nRESEARCH")
        reports = await asyncio.gather(*(
            run_worker(client, i, sub.task, docs, usage, limit, web=web)
            for i, sub in enumerate(sub_questions, start=1)
        ))
        findings = "\n\n".join(
            f"## {sub.title}\n{report}" for sub, report in zip(sub_questions, reports)
        )

        print("\nWRITE AND REVIEW")
        answer = await synthesise(client, question, findings, usage)
        issues: list[str] = []
        for attempt in range(MAX_REVISIONS + 1):
            issues = [] if web else check_citations(answer, docs)
            source = "code check"
            if not issues:
                verdict = await review(client, question, findings, answer, usage)
                issues, source = ([] if verdict.passed else verdict.issues), "reviewer"
            if not issues:
                print(f"  draft {attempt + 1}: passed")
                break
            print(f"  draft {attempt + 1}: {len(issues)} issue(s) from the {source}")
            for issue in issues:
                print(f"    - {issue}")
            if attempt == MAX_REVISIONS:
                break  # give up revising and report what is still open
            answer = await synthesise(
                client, question, findings, usage, feedback="\n".join(f"- {i}" for i in issues)
            )
    return answer, issues, usage


def main() -> int:
    parser = argparse.ArgumentParser(description="Research a question with a planner, workers and an evaluator.")
    parser.add_argument("question", nargs="?",
                        default="Who has to approve an order for six laptops at MYR 5,000 each, "
                                "what paperwork does it need, and is it capital expenditure?")
    parser.add_argument("--docs", type=Path, help="folder of .txt or .md files to research instead")
    parser.add_argument("--web", action="store_true", help="workers use web search (billed per search)")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1

    docs = {} if args.web else load_docs(args.docs)
    print(f"QUESTION\n  {args.question}\n")
    try:
        answer, open_issues, usage = asyncio.run(research(args.question, docs, web=args.web))
    except anthropic.AuthenticationError:
        print("[API key rejected. Check ANTHROPIC_API_KEY.]")
        return 1
    except anthropic.APIConnectionError:
        print("[no response: network failure or timeout. Try again.]")
        return 1
    except anthropic.APIStatusError as e:
        print(f"[API error {e.status_code} {e.type}: {e.api_message} | request {e.request_id}]")
        return 1

    print(f"\nANSWER\n{answer}")
    if open_issues:
        print("\nUNRESOLVED REVIEW ISSUES")
        for issue in open_issues:
            print(f"  - {issue}")
    print("\nTOKENS BY ROLE")
    print(usage.report())
    return 1 if open_issues else 0


if __name__ == "__main__":
    sys.exit(main())
