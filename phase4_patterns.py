"""Claude Python SDK - Phase 4 examples: Agent patterns.

Run one demo by name:

    python phase4_patterns.py chain        # 2. prompt chaining with a gate
    python phase4_patterns.py route        # 3. routing with a structured classifier
    python phase4_patterns.py parallel     # 4. sectioning and voting with asyncio
    python phase4_patterns.py orchestrate  # 5. orchestrator-workers
    python phase4_patterns.py evaluate     # 6. evaluator-optimizer
    python phase4_patterns.py multiagent   # 7. a lead agent delegating to subagents
    python phase4_patterns.py memory       # 8. the memory tool across two conversations
    python phase4_patterns.py websearch    # 9. a server tool, with pause_turn handling
    python phase4_patterns.py all          # everything except websearch (billed per search)

Setup is the same as Phase 1:
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.

Every pattern here is plain Python around messages.create. No framework.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Literal

from anthropic import Anthropic, AsyncAnthropic
from pydantic import BaseModel

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
# Used where a pattern benefits from a stronger model. Defaults to MODEL so the
# demos stay cheap. Try: CLAUDE_STRONG_MODEL=claude-sonnet-5-5
STRONG_MODEL = os.environ.get("CLAUDE_STRONG_MODEL", MODEL)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_client() -> Anthropic:
    return Anthropic()


_async_state: dict = {}


def _async() -> dict:
    """One async client and one semaphore per event loop.

    Each demo calls asyncio.run(), which creates a new loop, and async
    objects must not be shared between loops.
    """
    loop = asyncio.get_running_loop()
    if _async_state.get("loop") is not loop:
        _async_state.update(loop=loop, client=AsyncAnthropic(), limit=asyncio.Semaphore(5))
    return _async_state


def get_aclient() -> AsyncAnthropic:
    return _async()["client"]


def text_of(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


def heading(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def ask(prompt: str, *, system: str = "", model: str = MODEL, max_tokens: int = 1000) -> str:
    """One call, text in and text out. The building block of every workflow."""
    kwargs = {"system": system} if system else {}
    response = get_client().messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        **kwargs,
    )
    return text_of(response)


async def aask(prompt: str, *, system: str = "", model: str = MODEL, max_tokens: int = 800) -> str:
    """The async version, with a semaphore so parallel calls respect rate limits."""
    kwargs = {"system": system} if system else {}
    async with _async()["limit"]:
        response = await get_aclient().messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
    return text_of(response)


RAW_NOTES = """march close notes - rough
- revenue 436.8k vs budget 420k, two big invoices landed 30 and 31 march
- marketing 47.5k vs 25k budget!! regional campaign nobody told finance about
- cogs 197.3k vs 180k, supplier price rise from 1 march
- travel under by about 2.9k, sales conference moved to april
- IT software 24.3k vs 18k, annual renewal posted in one go
"""

VARIANCE_DATA = """Marketing cost centre, Marketing account, March 2026
budget MYR 25,000.00 | actual MYR 47,500.00 | variance MYR 22,500.00 | +90.0% | adverse
Ledger description: regional campaign invoices, agency fees"""


# --------------------------------------------------------------------------
# 2. Prompt chaining
# --------------------------------------------------------------------------


def demo_chain() -> None:
    heading("2. Prompt chaining: extract -> gate -> draft -> adapt")

    facts = ask(
        "List every figure and event in these notes as short bullet points. "
        f"Do not add anything that is not in the notes.\n\n{RAW_NOTES}"
    )
    print("step 1, facts:\n" + facts)

    # The gate is ordinary code. It runs before any more tokens are spent.
    if facts.count("\n") < 2:
        print("gate: too little to write about, stopping the chain")
        return
    print("\ngate: passed")

    draft = ask(
        "Write a month-end note for the CFO in under 120 words, using only these "
        f"facts:\n\n{facts}"
    )
    print("\nstep 2, CFO draft:\n" + draft)

    plain = ask(
        "Rewrite this for non-finance managers in plain English. Keep every figure "
        f"exactly as written:\n\n{draft}"
    )
    print("\nstep 3, plain-English version:\n" + plain)


# --------------------------------------------------------------------------
# 3. Routing
# --------------------------------------------------------------------------


class Route(BaseModel):
    category: Literal["policy_question", "data_question", "escalate"]
    reason: str


ROUTES = {
    "policy_question": {
        "model": MODEL,
        "system": "You answer questions about finance policy. If you have not been "
        "given the policy text, say what the policy would normally cover and tell "
        "the user to check the manual. Under 60 words.",
    },
    "data_question": {
        "model": STRONG_MODEL,
        "system": "You answer questions that need ledger data. You have no data "
        "access in this demo, so reply with the SQL you would run. Under 60 words.",
    },
}


def route(question: str) -> tuple[Route, str]:
    decision = get_client().messages.parse(
        model=MODEL,  # the classifier is the cheapest call in the system
        max_tokens=300,
        system="Classify a question sent to the finance team. Use escalate for "
        "anything about suspected fraud, legal matters or an individual's pay.",
        messages=[{"role": "user", "content": question}],
        output_format=Route,  # a closed set of labels, never free text
    ).parsed_output

    if decision.category == "escalate":
        return decision, "This one needs a person. It has been passed to the controller."
    chosen = ROUTES[decision.category]
    return decision, ask(question, system=chosen["system"], model=chosen["model"], max_tokens=300)


def demo_route() -> None:
    heading("3. Routing: classify first, then use a specialised prompt")
    for question in (
        "Can I claim a hotel that costs MYR 500 a night?",
        "Which cost centre spent the most on travel in Q1?",
        "I think a supplier is sending us duplicate invoices on purpose.",
    ):
        decision, answer = route(question)
        print(f"\nQ: {question}")
        print(f"   route : {decision.category} ({decision.reason})")
        print(f"   answer: {answer}")


# --------------------------------------------------------------------------
# 4. Parallelisation
# --------------------------------------------------------------------------

BOARD_PAPER = """Proposal: replace the ERP system in 2027.
Cost is MYR 1.2 million over three years, or about MYR 500,000 a year.
Payback is expected in 18 months through efficiency synergies and headcount
optimisation. There is some implementation risk and a data migration risk.
The vendor has delivered similar projects. EBITDA impact is accretive."""


async def review_sections(paper: str) -> dict[str, str]:
    """Sectioning: independent reviewers, each with one job, run at the same time."""
    lenses = {
        "numbers": "Check whether the figures are internally consistent. List each "
        "inconsistency in one line. If none, say so.",
        "clarity": "List each phrase a non-finance director would not understand.",
        "risks": "List each risk the paper mentions but does not quantify.",
    }
    answers = await asyncio.gather(*(aask(paper, system=s, max_tokens=300) for s in lenses.values()))
    return dict(zip(lenses, answers))


async def vote(description: str, votes: int = 5) -> tuple[bool, int]:
    """Voting: the same question several times, decided by majority."""
    system = (
        "Is this spend capital expenditure under a typical capitalisation policy? "
        "Reply with YES or NO only."
    )
    answers = await asyncio.gather(
        *(aask(description, system=system, max_tokens=5) for _ in range(votes))
    )
    yes = sum(answer.strip().upper().startswith("YES") for answer in answers)
    return yes > votes / 2, yes


async def demo_parallel_main() -> None:
    heading("4. Parallelisation: sectioning and voting")
    print("a) Sectioning: three reviewers read the same board paper")
    for lens, answer in (await review_sections(BOARD_PAPER)).items():
        print(f"\n[{lens}]\n{answer}")

    print("\nb) Voting: is this capex?")
    for description in (
        "New CNC machine for plant 2, MYR 380,000, five-year life",
        "Annual licence renewal for the accounting software",
        "Major overhaul extending a delivery truck's life by four years",
    ):
        decision, yes = await vote(description)
        print(f"   {'CAPEX' if decision else 'OPEX '} ({yes}/5 voted yes)  {description}")


def demo_parallel() -> None:
    asyncio.run(demo_parallel_main())


# --------------------------------------------------------------------------
# 5. Orchestrator-workers
# --------------------------------------------------------------------------


class Subtask(BaseModel):
    title: str
    instructions: str  # everything the worker needs: it sees nothing else


class Plan(BaseModel):
    subtasks: list[Subtask]


MAX_SUBTASKS = 4


async def orchestrate(request: str) -> str:
    # 1. Plan. Structured output makes the plan a list the code can loop over.
    plan = (
        await get_aclient().messages.parse(
            model=STRONG_MODEL,
            max_tokens=1500,
            system="Break the request into 2 to 4 independent subtasks for separate "
            "analysts. Each instruction must stand alone: state the goal, the output "
            "format (bullet points, under 80 words) and what to leave out.",
            messages=[{"role": "user", "content": request}],
            output_format=Plan,
        )
    ).parsed_output
    subtasks = plan.subtasks[:MAX_SUBTASKS]  # the cap is enforced in code as well
    for i, task in enumerate(subtasks, start=1):
        print(f"  subtask {i}: {task.title}")

    # 2. Work. One call per subtask, in parallel, each with a fresh context.
    results = await asyncio.gather(*(aask(task.instructions, max_tokens=400) for task in subtasks))

    # 3. Synthesise. The orchestrator sees the results, not the workers' effort.
    findings = "\n\n".join(f"## {t.title}\n{r}" for t, r in zip(subtasks, results))
    return await aask(
        f"Request: {request}\n\nFindings from the analysts:\n{findings}\n\n"
        "Write the final answer in under 150 words.",
        model=STRONG_MODEL,
    )


def demo_orchestrate() -> None:
    heading("5. Orchestrator-workers: the plan is decided at run time")
    request = (
        "We are considering moving our month-end close from 8 working days to 5. "
        "What should we look at before committing?"
    )
    print("request:", request)
    print("\nfinal answer:\n" + asyncio.run(orchestrate(request)))


# --------------------------------------------------------------------------
# 6. Evaluator-optimizer
# --------------------------------------------------------------------------


class Review(BaseModel):
    passed: bool
    issues: list[str]  # specific and actionable; empty when passed


RUBRIC = """You review variance commentary. Pass it only if ALL of these hold:
1. Every figure in it appears in the source data, unchanged.
2. The variance is described as adverse or favourable, matching the source data.
3. No cause is stated as fact. Causes are phrased as possibilities to check.
4. It is under 60 words.
List each failure as a separate issue and quote the offending text."""


def write_with_review(data: str, max_rounds: int = 3) -> tuple[str, list[str]]:
    # A deliberately loose first prompt, so the evaluator has something to catch.
    draft = ask(f"Write variance commentary explaining why this happened:\n{data}", max_tokens=300)
    issues: list[str] = []
    for round_number in range(1, max_rounds + 1):
        review = get_client().messages.parse(
            model=STRONG_MODEL,
            max_tokens=800,
            system=RUBRIC,  # the evaluator has a fresh context and explicit criteria
            messages=[
                {"role": "user", "content": f"Source data:\n{data}\n\nCommentary:\n{draft}"}
            ],
            output_format=Review,
        ).parsed_output
        print(f"\n  round {round_number} draft: {draft}")
        if review.passed:
            print("  verdict: PASS")
            return draft, []
        issues = review.issues
        print("  verdict: FAIL")
        for issue in issues:
            print(f"    - {issue}")
        draft = ask(
            f"Source data:\n{data}\n\nYour draft:\n{draft}\n\nA reviewer found these "
            "problems:\n" + "\n".join(f"- {i}" for i in issues) + "\n\nRewrite the draft "
            "to fix every problem. Reply with the commentary only.",
            max_tokens=300,
        )
    return draft, issues  # best effort, with whatever is still open


def demo_evaluate() -> None:
    heading("6. Evaluator-optimizer: write, grade against a rubric, revise")
    final, open_issues = write_with_review(VARIANCE_DATA)
    print("\nfinal:", final)
    print("open issues:", open_issues or "none")


# --------------------------------------------------------------------------
# 7. Multi-agent: a subagent is an agent loop behind a tool
# --------------------------------------------------------------------------

ACCOUNTS = {  # sample data, MYR
    "1000": {"name": "Cash at bank", "balance": 482_350.75},
    "1200": {"name": "Accounts receivable", "balance": 913_020.10},
    "2000": {"name": "Accounts payable", "balance": -377_415.40},
}
MYR_TO = {"MYR": 1.0, "USD": 0.22, "EUR": 0.20, "SGD": 0.30}  # made-up sample rates


def get_account_balance(account_code: str) -> dict:
    if account_code not in ACCOUNTS:
        raise ValueError(f"Unknown account code {account_code!r}. Valid: {', '.join(ACCOUNTS)}.")
    return {"account_code": account_code, **ACCOUNTS[account_code], "currency": "MYR"}


def get_fx_rate(base: str, quote: str) -> dict:
    if base not in MYR_TO or quote not in MYR_TO:
        raise ValueError(f"Unsupported currency. Supported: {', '.join(MYR_TO)}.")
    return {"base": base, "quote": quote, "rate": round(MYR_TO[quote] / MYR_TO[base], 6)}


def tool(name: str, description: str, properties: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


ANALYST_TOOLS = [
    tool(
        "get_account_balance",
        "Returns the current balance of one general ledger account in MYR, with its "
        "name. Identify the account by its four-digit code, e.g. 1000 for cash at bank, "
        "1200 for accounts receivable, 2000 for accounts payable.",
        {"account_code": {"type": "string", "description": "Four-digit account code"}},
    ),
    tool(
        "get_fx_rate",
        "Returns the exchange rate between two currencies: one unit of base equals "
        "rate units of quote. Supported codes are MYR, USD, EUR and SGD.",
        {
            "base": {"type": "string", "description": "Currency to convert from"},
            "quote": {"type": "string", "description": "Currency to convert to"},
        },
    ),
]
ANALYST_HANDLERS = {"get_account_balance": get_account_balance, "get_fx_rate": get_fx_rate}
ANALYST_SYSTEM = (
    "You are a ledger analyst. Use the tools for every figure. Show the conversion "
    "arithmetic. Reply with the result in two lines or fewer."
)

DELEGATE = tool(
    "ask_ledger_analyst",
    "Hands one self-contained question to a ledger analyst who can look up account "
    "balances and exchange rates. Use it for any figure. The analyst sees only the "
    "task text you write, so name the account, the currency wanted and the output "
    "format. It returns its final answer as text. Give each analyst ONE account.",
    {"task": {"type": "string", "description": "The complete task for the analyst"}},
)
LEAD_SYSTEM = (
    "You coordinate ledger analysts. Delegate each lookup with ask_ledger_analyst, "
    "one account per task, and send independent tasks in the same turn. Then combine "
    "the answers. Do not invent figures. Use at most 3 analysts."
)

TOKENS = {"lead": 0, "subagents": 0}


def execute(block, handlers: dict) -> dict:
    try:
        output = handlers[block.name](**block.input)
        content = output if isinstance(output, str) else json.dumps(output)
        return {"type": "tool_result", "tool_use_id": block.id, "content": content}
    except Exception as exc:
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": f"{type(exc).__name__}: {exc}",
            "is_error": True,
        }


def run_agent(messages: list, *, system: str, tools: list, handlers: dict,
              role: str, max_turns: int = 8, parallel: bool = False):
    """The Phase 2 loop. `role` only labels the token count and the trace."""
    indent = "" if role == "lead" else "      "
    label = "lead" if role == "lead" else "subagent"
    for _ in range(max_turns):
        response = get_client().messages.create(
            model=MODEL, max_tokens=1500, system=system, tools=tools, messages=messages
        )
        TOKENS[role] += response.usage.input_tokens + response.usage.output_tokens
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return response

        calls = [block for block in response.content if block.type == "tool_use"]
        for block in calls:
            print(f"{indent}{label} calls {block.name}({json.dumps(block.input)[:90]})")
        if parallel and len(calls) > 1:
            # Independent subagents run at the same time. map() keeps the order.
            with ThreadPoolExecutor(max_workers=len(calls)) as pool:
                results = list(pool.map(lambda b: execute(b, handlers), calls))
        else:
            results = [execute(block, handlers) for block in calls]
        messages.append({"role": "user", "content": results})  # all results, one message
    raise RuntimeError(f"{label}: no final answer after {max_turns} turns")


def run_subagent(task: str) -> str:
    """A complete agent loop with its own history. Only its final text leaves."""
    messages = [{"role": "user", "content": task}]  # a fresh context every time
    final = run_agent(
        messages, system=ANALYST_SYSTEM, tools=ANALYST_TOOLS,
        handlers=ANALYST_HANDLERS, role="subagents", max_turns=6,
    )
    answer = text_of(final)
    print(f"      subagent returns: {answer[:100]}")
    return answer


def demo_multiagent() -> None:
    heading("7. Multi-agent: a lead agent delegating to subagents")
    TOKENS.update(lead=0, subagents=0)
    question = "Compare our cash at bank with our accounts payable, both in USD."
    print("question:", question, "\n")
    final = run_agent(
        [{"role": "user", "content": question}],
        system=LEAD_SYSTEM,
        tools=[DELEGATE],  # the lead has ONE tool; subagents do not get it (depth 1)
        handlers={"ask_ledger_analyst": run_subagent},
        role="lead",
        parallel=True,
    )
    print("\nanswer:", text_of(final))
    total = TOKENS["lead"] + TOKENS["subagents"]
    print(f"\ntokens: lead {TOKENS['lead']} + subagents {TOKENS['subagents']} = {total}")
    print("The lead's context never held a balance lookup or an FX rate, only the answers.")


# --------------------------------------------------------------------------
# 8. The memory tool
# --------------------------------------------------------------------------


def demo_memory() -> None:
    heading("8. The memory tool: notes that outlive the conversation")
    from anthropic.tools import BetaLocalFilesystemMemoryTool  # SDK helper, beta namespace

    client = get_client()
    with tempfile.TemporaryDirectory() as folder:
        memory = BetaLocalFilesystemMemoryTool(base_path=folder)

        def converse(text: str) -> str:
            runner = client.beta.messages.tool_runner(
                model=MODEL,
                max_tokens=1024,
                max_iterations=6,
                tools=[memory],  # Claude issues file commands, the helper runs them
                messages=[{"role": "user", "content": text}],  # a NEW conversation
            )
            return text_of(runner.until_done())

        print("conversation 1:", converse(
            "Remember this for later: cost centre 4420 is Marketing and its owner is Aisha."
        ))
        print("\nfiles written by Claude:")
        for root, _, files in os.walk(folder):
            for name in files:
                print("  ", os.path.relpath(os.path.join(root, name), folder))
        print("\nconversation 2:", converse(
            "Check your memory. Who owns cost centre 4420?"
        ))


# --------------------------------------------------------------------------
# 9. A server tool, with pause_turn handling
# --------------------------------------------------------------------------


def demo_websearch() -> None:
    heading("9. Web search: a server tool")
    tools = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]
    messages = [
        {
            "role": "user",
            "content": "What is Bank Negara Malaysia's current overnight policy rate, "
            "and when was it last changed? Cite your sources.",
        }
    ]
    response = None
    for _ in range(5):  # our own cap on continuations
        response = get_client().messages.create(
            model=MODEL, max_tokens=2000, tools=tools, messages=messages
        )
        # Unchanged content: it carries encrypted search results the API verifies.
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "pause_turn":
            break  # pause_turn means "send this back and I will carry on"
        print("[pause_turn: continuing]")

    sources = []
    for block in response.content:
        if block.type == "server_tool_use":
            print("searched:", block.input.get("query"))
        elif block.type == "text":
            print(block.text, end="")
            for citation in getattr(block, "citations", None) or []:
                url = getattr(citation, "url", None)
                if url and url not in sources:
                    sources.append(url)
    print("\n\nsources:")
    for url in sources:
        print("  ", url)
    print("billed searches:", getattr(response.usage, "server_tool_use", None))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

DEMOS = {
    "chain": demo_chain,
    "route": demo_route,
    "parallel": demo_parallel,
    "orchestrate": demo_orchestrate,
    "evaluate": demo_evaluate,
    "multiagent": demo_multiagent,
    "memory": demo_memory,
    "websearch": demo_websearch,
}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in (*DEMOS, "all"):
        print(__doc__)
        return 1
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1

    names = [n for n in DEMOS if n != "websearch"] if argv[1] == "all" else [argv[1]]
    for name in names:
        DEMOS[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
