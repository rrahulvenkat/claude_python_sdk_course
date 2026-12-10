# Claude Python SDK Course

Hands-on scripts for learning the Anthropic Python SDK (`anthropic` 2.x) and the
Claude Agent SDK (`claude-agent-sdk`), in six phases. Each phase has a notes doc, a
set of small demos, and a build project. The examples use finance and FP&A tasks:
ledgers, budgets, variances and policies.

## Course map

| Phase | Notes | Demos | Build project |
| --- | --- | --- | --- |
| 0. Start Here: index, coverage map, cheat sheet | [00-start-here.pdf](notes/00-start-here.pdf) | `extras_examples.py` | — |
| 1. Core Messages API | [01-core-messages-api.pdf](notes/01-core-messages-api.pdf) | `phase1_examples.py` | `chatbot.py` |
| 2. Tool Use | [02-tool-use.pdf](notes/02-tool-use.pdf) | `phase2_examples.py` | `ledger_agent.py` |
| 3. Production Features | [03-production-features.pdf](notes/03-production-features.pdf) | `phase3_examples.py` | `variance_commentary.py` |
| 4. Agent Patterns | [04-agent-patterns.pdf](notes/04-agent-patterns.pdf) | `phase4_patterns.py` | `research_agent.py` |
| 5. Claude Agent SDK | [05-claude-agent-sdk.pdf](notes/05-claude-agent-sdk.pdf) | `phase5_agent_sdk.py` | `ledger_agent_sdk.py` |
| 6. Shipping to Production | [06-shipping-to-production.pdf](notes/06-shipping-to-production.pdf) | `production_kit.py` | `eval_ledger_agent.py` |

All the notes in one file: [claude-python-sdk-course-notes.pdf](claude-python-sdk-course-notes.pdf).
Links to the original Claude docs are in [NOTES.md](NOTES.md). Those links are private
to the account that owns the docs.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # anthropic>=2.0, python-dotenv
pip install claude-agent-sdk             # only needed for Phase 5
```

Put your API key in a `.env` file in the project root (it is git-ignored):

```
ANTHROPIC_API_KEY=sk-ant-...
```

or export it in your shell. Every demo makes real API calls. On the default model
(Claude Haiku 5.5) running all the Phase 1 demos costs a fraction of a US cent.

## Running the demos

Each demo script takes a demo name, or `all`:

```bash
python phase1_examples.py first
python phase1_examples.py all
```

### Phase 1: Core Messages API

| Demo | Topic |
| --- | --- |
| `first` | First call |
| `anatomy` | Request and response anatomy |
| `system` | System prompts |
| `multiturn` | Conversation history |
| `stream` | Streaming |
| `async` | Async client, concurrent calls |
| `errors` | Errors, retries, timeouts |
| `cost` | Tokens and cost |

**Build project: `chatbot.py`.** A streaming CLI chatbot with history and per-turn cost.

```bash
python chatbot.py
python chatbot.py --model claude-sonnet-5-5 --system "You are a terse FP&A analyst."
```

In-chat commands: `/reset`, `/system <text>`, `/cost`, `/history`, `/help`, `/quit`.

### Phase 2: Tool Use

| Demo | Topic |
| --- | --- |
| `roundtrip` | Define a tool, one round trip by hand |
| `loop` | The agent loop, with a chained call |
| `errors` | A failing tool and `is_error` |
| `parallel` | Parallel tool calls, and turning them off |
| `choice` | `tool_choice`: none and forced |
| `runner` | The SDK tool runner (beta) |

**Build project: `ledger_agent.py`.** Answers questions about a general ledger by
writing SQL. The first run creates `ledger.db`, a SQLite ledger with accounts, cost
centres, six months of entries and a budget. It has two tools (`get_schema` and a
read-only `run_sql`) and a hand-written agent loop. Guardrails: a read-only
connection, a SELECT-only check, a row cap, a query timeout and a turn cap.

```bash
python ledger_agent.py "Which cost centre is most over budget in March 2026?"
python ledger_agent.py                       # interactive: /reset /cost /quit
python ledger_agent.py --model claude-sonnet-5-5 --max-turns 12
```

### Phase 3: Production Features

| Demo | Topic |
| --- | --- |
| `parse` | Structured outputs with Pydantic |
| `json` | Structured outputs, schema by hand |
| `thinking` | Adaptive thinking at two effort levels |
| `cache` | Prompt caching: write, then read |
| `image` | Send an image (generated in memory) |
| `pdf` | Send a PDF, with citations |
| `citations` | Citations on a plain-text document |
| `files` | Files API: upload, use, delete |
| `batch` | Message Batches: submit, poll, read (not in `all`, it can take minutes) |
| `budget` | Count tokens and check model limits |

**Build project: `variance_commentary.py`.** Budget-vs-actual variance commentary
as validated JSON. Python computes every number. Claude writes the words: a
headline, likely drivers and a question for each line. Python then validates the
reply against the schema.

```bash
python variance_commentary.py
python variance_commentary.py --csv my_variances.csv --period "April 2026"
python variance_commentary.py --effort high --model claude-sonnet-5-5 --json report.json
```

The CSV needs this header: `cost_centre,account,account_type,budget,actual`.

### Phase 4: Agent Patterns

Plain Python around `messages.create`, with no framework.

| Demo | Topic |
| --- | --- |
| `chain` | Prompt chaining with a gate |
| `route` | Routing with a structured classifier |
| `parallel` | Sectioning and voting with asyncio |
| `orchestrate` | Orchestrator-workers |
| `evaluate` | Evaluator-optimizer |
| `multiagent` | A lead agent delegating to subagents |
| `memory` | The memory tool across two conversations |
| `websearch` | A server tool, with `pause_turn` handling (not in `all`, billed per search) |

**Build project: `research_agent.py`.** A planner splits the question into
sub-questions, parallel workers research them, a synthesiser writes the answer and
an evaluator checks the citations. By default it searches a small built-in library
of finance policies.

```bash
python research_agent.py "Who has to approve a MYR 30,000 laptop order, and is it capex?"
python research_agent.py --docs ./my_policies "What is our hotel limit abroad?"
python research_agent.py --web "What changed in IFRS 18 for the income statement?"
```

### Phase 5: Claude Agent SDK

Needs `pip install claude-agent-sdk`. Demos that edit files work in a temporary
directory that is deleted afterwards.

| Demo | Topic |
| --- | --- |
| `first` | `query()`: an agent that fixes a buggy file |
| `client` | `ClaudeSDKClient`: a two-turn conversation |
| `tools` | Your own tools through an in-process MCP server |
| `approve` | A `can_use_tool` approval callback |
| `hooks` | `PreToolUse` and `PostToolUse` hooks |
| `session` | Resume a session by ID |
| `subagents` | A subagent defined in code |
| `structured` | A JSON-schema final answer |

**Build project: `ledger_agent_sdk.py`.** The Phase 2 ledger agent rebuilt on the
Agent SDK. It imports the database code and tool functions from `ledger_agent.py`,
so keep both files in the same folder.

```bash
python ledger_agent_sdk.py "Which expense line was most over budget in March 2026?"
python ledger_agent_sdk.py                   # interactive
```

### Phase 6: Shipping to Production

**`production_kit.py`** wraps `client.messages.create()` with JSON-line logging
(request ID, tokens, cost, latency, feature tag), a spending budget and model
fallback. It doesn't add its own retry loop, because the SDK already retries.

```bash
python production_kit.py demo                # three tagged calls, then a summary
python production_kit.py report              # summarise llm_calls.jsonl
```

```python
from production_kit import LLM, BudgetExceeded

llm = LLM(budget_usd=2.00, fallback_models=["claude-sonnet-5-5"])
message = llm.create(
    tag="variance-commentary",
    model="claude-haiku-5-5",
    max_tokens=1000,
    messages=[{"role": "user", "content": "..."}],
)
```

**Build project: `eval_ledger_agent.py`.** An eval suite for the ledger agent. It
computes expected values from the database at run time and grades each answer with
code checks, plus an optional model judge.

```bash
python eval_ledger_agent.py                  # every case, one trial each
python eval_ledger_agent.py --trials 3       # pass rates, not single passes
python eval_ledger_agent.py --only overrun,no-data --judge
python eval_ledger_agent.py --min-pass 0.9   # exit 1 below 90%: a CI gate
```

### Extras

`extras_examples.py` covers SDK mechanics the phases didn't need: `raw` (request ID
and rate-limit headers), `pages` (pagination), `events` (raw streaming events),
`stop` (stop sequences and metadata), `sysmsg` (a system message mid-conversation),
`search` (search_result blocks with citations) and `budget` (a task budget for an
agentic loop, beta).

`ollama.py` points the `anthropic` client at a local Ollama server
(`http://localhost:11434`) through Ollama's Anthropic-compatible API, using
`qwen2.5-coder:7b`.

## Project layout

```
.
├── README.md
├── NOTES.md                             links to the course notes
├── claude-python-sdk-course-notes.pdf   all notes in one PDF
├── notes/                               one PDF per phase
├── requirements.txt
├── phase1_examples.py … phase5_agent_sdk.py
├── chatbot.py, ledger_agent.py, variance_commentary.py,
│   research_agent.py, ledger_agent_sdk.py, eval_ledger_agent.py
├── production_kit.py
├── extras_examples.py
└── ollama.py
```
