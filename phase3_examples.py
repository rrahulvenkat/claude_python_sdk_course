"""Claude Python SDK - Phase 3 examples: Production features.

Run one demo by name:

    python phase3_examples.py parse       # 2. structured outputs with Pydantic
    python phase3_examples.py json        # 2. structured outputs, schema by hand
    python phase3_examples.py thinking    # 3. adaptive thinking at two effort levels
    python phase3_examples.py cache       # 4. prompt caching: write, then read
    python phase3_examples.py image       # 5. send an image (generated here)
    python phase3_examples.py pdf         # 5-6. send a PDF (generated here), with citations
    python phase3_examples.py citations   # 6. citations on a plain-text document
    python phase3_examples.py files       # 5. Files API: upload, use, delete
    python phase3_examples.py batch       # 7. Message Batches: submit, poll, read
    python phase3_examples.py budget      # 8. count tokens and check model limits
    python phase3_examples.py all         # everything except batch (it can take minutes)

Setup is the same as Phase 1, plus pydantic (already a dependency of anthropic):
    pip install -r requirements.txt       (anthropic 2.x, Python 3.10+)
    ANTHROPIC_API_KEY in a .env file next to this script, or exported.

The image and PDF demos build their own sample files in memory, so there is
nothing to download.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import sys
import time
import zlib
from functools import lru_cache
from typing import Literal

from anthropic import Anthropic
from pydantic import BaseModel

try:  # python-dotenv is optional: without it, export the key in your shell
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")


@lru_cache(maxsize=1)
def get_client() -> Anthropic:
    return Anthropic()


def text_of(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


def heading(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def show_usage(label: str, usage) -> None:
    """Print the usage fields, including the two cache counters when present."""
    written = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    print(
        f"{label}: cache_write={written} cache_read={read} "
        f"uncached_input={usage.input_tokens} output={usage.output_tokens}"
    )


# --------------------------------------------------------------------------
# Sample content used by several demos
# --------------------------------------------------------------------------

INVOICE_EMAIL = """Hi team,

Please find attached invoice INV-2026-0318 from Syarikat Awan Biru Sdn Bhd
for cloud hosting in March. The total is MYR 18,450.00 and payment is due
on 30 April 2026. Let me know if you need the PO number.

Regards, Farah"""

TRAVEL_POLICY = (
    "Travel policy 2026. Economy class is required for flights under six hours. "
    "The hotel limit is MYR 450 per night in Malaysia and USD 220 per night abroad. "
    "Exceptions to the hotel limit must be approved in writing by the cost centre owner "
    "before the trip. Meals are reimbursed up to MYR 120 per day with receipts. "
    "Claims must be submitted within 30 days of returning."
)


def reference_text() -> str:
    """A long, stable block of text: big enough to clear the caching minimum."""
    lines = ["Chart of accounts reference. Use these definitions when classifying postings."]
    for code in range(6000, 6120, 2):
        lines.append(
            f"Account {code}: operating expense sub-ledger {code - 5999}. "
            "Post only approved, invoiced costs for the current period. "
            "Accruals reverse on the first working day of the next month."
        )
    return "\n".join(lines)


def make_bar_chart_png(values=(40, 95, 65), width=420, height=280) -> bytes:
    """Draw three coloured bars on white and encode a PNG with the standard library."""
    colours = [(214, 69, 65), (46, 139, 87), (65, 105, 225)]  # red, green, blue
    white = (255, 255, 255)
    rows = [[white] * width for _ in range(height)]
    bar_width, gap, base = 80, 40, height - 20
    for i, value in enumerate(values):
        left = gap + i * (bar_width + gap)
        bar_top = base - int(value / 100 * (height - 60))
        for y in range(bar_top, base):
            for x in range(left, left + bar_width):
                rows[y][x] = colours[i]
    raw = b"".join(b"\x00" + bytes(c for pixel in row for c in pixel) for row in rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def make_pdf(lines: list[str]) -> bytes:
    """Build a one-page, text-only PDF by hand. Enough for a demo, not a PDF library."""

    def escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    body = " ".join(f"({escape(line)}) Tj T*" for line in lines)
    stream = f"BT /F1 12 Tf 72 720 Td 16 TL {body} ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % (len(objects) + 1)
    out += b"startxref\n%d\n%%%%EOF\n" % xref_at
    return bytes(out)


def b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")


# --------------------------------------------------------------------------
# 2. Structured outputs
# --------------------------------------------------------------------------


class Invoice(BaseModel):
    vendor: str
    invoice_number: str
    currency: Literal["MYR", "USD", "EUR", "SGD"]
    total: float
    due_date: str  # ISO date, e.g. 2026-04-30


def demo_parse() -> None:
    heading("2. Structured outputs with Pydantic: client.messages.parse()")
    response = get_client().messages.parse(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {"role": "user", "content": f"Extract the invoice fields.\n\n{INVOICE_EMAIL}"}
        ],
        output_format=Invoice,  # the SDK builds the schema and validates the reply
    )
    print("stop_reason:", response.stop_reason)
    if response.stop_reason != "end_turn":
        print("Not a complete answer, so the schema guarantee does not apply.")
        return
    invoice = response.parsed_output  # a real Invoice instance
    print("type       :", type(invoice).__name__)
    print("vendor     :", invoice.vendor)
    print("total      :", invoice.total, invoice.currency)
    print("due_date   :", invoice.due_date)


def demo_json() -> None:
    heading("2. Structured outputs by hand: output_config.format")
    schema = {
        "type": "object",
        "properties": {
            "vendor": {"type": "string"},
            "invoice_number": {"type": "string"},
            "currency": {"type": "string", "enum": ["MYR", "USD", "EUR", "SGD"]},
            "total": {"type": "number"},
            "due_date": {"type": "string", "description": "ISO date, e.g. 2026-04-30"},
        },
        "required": ["vendor", "invoice_number", "currency", "total", "due_date"],
        "additionalProperties": False,  # required on every object
    }
    response = get_client().messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {"role": "user", "content": f"Extract the invoice fields.\n\n{INVOICE_EMAIL}"}
        ],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    print("stop_reason:", response.stop_reason)
    if response.stop_reason == "end_turn":
        data = json.loads(text_of(response))  # safe: the reply matches the schema
        print(json.dumps(data, indent=2))


# --------------------------------------------------------------------------
# 3. Thinking and effort
# --------------------------------------------------------------------------


def demo_thinking() -> None:
    heading("3. Adaptive thinking at two effort levels")
    question = (
        "A cost centre has a budget of 120,000. It has spent 95,000 after 9 months. "
        "If spending continues at the same monthly rate, will it finish the year over "
        "or under budget, and by how much?"
    )
    for effort in ("low", "high"):
        response = get_client().messages.create(
            model=MODEL,
            max_tokens=8000,  # must cover thinking AND the answer
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": effort},
            messages=[{"role": "user", "content": question}],
        )
        print(f"\n--- effort={effort} ---")
        print("block types  :", [block.type for block in response.content])
        for block in response.content:
            if block.type == "thinking" and block.thinking:
                print("thinking     :", block.thinking[:200].replace("\n", " "), "...")
        print("answer       :", text_of(response)[:300])
        print("output tokens:", response.usage.output_tokens, "(thinking is billed as output)")


# --------------------------------------------------------------------------
# 4. Prompt caching
# --------------------------------------------------------------------------


def demo_cache() -> None:
    heading("4. Prompt caching: the first call writes, the second reads")
    system = reference_text()
    count = get_client().messages.count_tokens(
        model=MODEL, system=system, messages=[{"role": "user", "content": "x"}]
    )
    print("prefix size:", count.input_tokens, "tokens (the 5.5 models need at least 512)")

    for attempt, question in enumerate(
        ["What is account 6010 used for?", "When do accruals reverse?"], start=1
    ):
        response = get_client().messages.create(
            model=MODEL,
            max_tokens=200,
            cache_control={"type": "ephemeral"},  # automatic caching, 5-minute lifetime
            system=system,
            messages=[{"role": "user", "content": question}],
        )
        show_usage(f"call {attempt}", response.usage)
        print("  answer:", text_of(response)[:120])
    print("\nExpect cache_write > 0 on call 1 and cache_read > 0 on call 2.")
    print("If both stay 0, the prefix was under the model's minimum.")


# --------------------------------------------------------------------------
# 5. Images, PDFs and the Files API
# --------------------------------------------------------------------------


def demo_image() -> None:
    heading("5. Send an image")
    png = make_bar_chart_png()
    print(f"generated a {len(png)}-byte PNG: red, green and blue bars at 40, 95 and 65")
    response = get_client().messages.create(
        model=MODEL,
        max_tokens=300,
        messages=[
            {
                "role": "user",
                "content": [  # the image goes before the question
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": b64(png)},
                    },
                    {
                        "type": "text",
                        "text": "This chart has three coloured bars. Which colour is "
                        "tallest and which is shortest?",
                    },
                ],
            }
        ],
    )
    print("answer:", text_of(response))
    print("input tokens:", response.usage.input_tokens, "(420x280 px is 15 x 10 = 150 patches)")


def print_cited(response) -> None:
    """Print answer text with each citation in brackets after the claim it supports."""
    for block in response.content:
        if block.type != "text":
            continue
        print(block.text, end="")
        for citation in getattr(block, "citations", None) or []:
            where = ""
            if citation.type == "page_location":
                where = f" p.{citation.start_page_number}"
            elif citation.type == "char_location":
                where = f" chars {citation.start_char_index}-{citation.end_char_index}"
            print(f" [{citation.document_title}{where}: {citation.cited_text.strip()!r}]", end="")
    print()


def demo_pdf() -> None:
    heading("5-6. Send a PDF, with citations")
    pdf = make_pdf(
        [
            "Q1 2026 management pack - summary",
            "Revenue was MYR 1,268,400 against a budget of MYR 1,260,000.",
            "Marketing spend in March was MYR 47,500 against a budget of MYR 25,000.",
            "The overrun was caused by an unplanned regional campaign.",
            "Headcount at the end of the quarter was 84.",
        ]
    )
    print(f"generated a {len(pdf)}-byte, one-page PDF")
    response = get_client().messages.create(
        model=MODEL,
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": b64(pdf),
                        },
                        "title": "Q1 2026 management pack",
                        "citations": {"enabled": True},
                    },
                    {"type": "text", "text": "How much was marketing over budget, and why?"},
                ],
            }
        ],
    )
    print_cited(response)


def demo_citations() -> None:
    heading("6. Citations on a plain-text document")
    response = get_client().messages.create(
        model=MODEL,
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "text",
                            "media_type": "text/plain",
                            "data": TRAVEL_POLICY,
                        },
                        "title": "Travel policy 2026",
                        "citations": {"enabled": True},
                    },
                    {
                        "type": "text",
                        "text": "What is the hotel limit per night, and who approves exceptions?",
                    },
                ],
            }
        ],
    )
    print_cited(response)
    print("\nEach bracket shows the exact passage that supports the text before it.")


def demo_files() -> None:
    heading("5. Files API: upload once, reference by ID, delete")
    client = get_client()
    uploaded = client.files.upload(
        file=("travel_policy.txt", TRAVEL_POLICY.encode("utf-8"), "text/plain"),
    )
    print("uploaded:", uploaded.id)
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "document", "source": {"type": "file", "file_id": uploaded.id}},
                        {"type": "text", "text": "How long do I have to submit a claim?"},
                    ],
                }
            ],
        )
        print("answer  :", text_of(response))
        print("metadata:", client.files.retrieve_metadata(uploaded.id))
    finally:
        client.files.delete(uploaded.id)  # files persist until you delete them
        print("deleted :", uploaded.id)


# --------------------------------------------------------------------------
# 7. Message Batches
# --------------------------------------------------------------------------

LEDGER_LINES = [
    "Office rent, March",
    "New CNC machine for plant 2",
    "Consulting fees billed to client",
    "Annual software subscription",
    "Sale of finished goods, invoice 8841",
    "Replacement laptop batteries",
]


def print_batch_results(batch_id: str) -> None:
    labels = {}
    for entry in get_client().messages.batches.results(batch_id):
        match entry.result.type:
            case "succeeded":
                labels[entry.custom_id] = text_of(entry.result.message).strip()
            case other:  # errored, canceled or expired: never billed
                labels[entry.custom_id] = f"<{other}>"
    # Results arrive in any order: match them back by custom_id.
    for i, line in enumerate(LEDGER_LINES):
        print(f"  {labels.get(f'line-{i}', '<missing>'):10} {line}")


def demo_batch(batch_id: str | None = None) -> None:
    heading("7. Message Batches: half price, asynchronous")
    client = get_client()

    if batch_id is None:
        batch = client.messages.batches.create(
            requests=[
                {
                    "custom_id": f"line-{i}",  # your key for matching results later
                    "params": {  # the same fields as messages.create
                        "model": MODEL,
                        "max_tokens": 50,
                        "system": "Classify the ledger line as OPEX, CAPEX or REVENUE. "
                        "Reply with one word.",
                        "messages": [{"role": "user", "content": line}],
                    },
                }
                for i, line in enumerate(LEDGER_LINES)
            ]
        )
        batch_id = batch.id
        print("submitted:", batch_id)

    deadline = time.monotonic() + 600
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        print(f"  status={batch.processing_status} counts={batch.request_counts}")
        if batch.processing_status == "ended":
            break
        if time.monotonic() > deadline:
            print("Still running. Fetch the results later with:")
            print(f"  python phase3_examples.py batch {batch_id}")
            return
        time.sleep(15)

    print_batch_results(batch_id)


# --------------------------------------------------------------------------
# 8. Token budgeting
# --------------------------------------------------------------------------


def demo_budget() -> None:
    heading("8. Count tokens and check the model's limits")
    client = get_client()
    system = reference_text()
    tools = [
        {
            "name": "get_account_balance",
            "description": "Returns the current balance of one general ledger account in MYR.",
            "input_schema": {
                "type": "object",
                "properties": {"account_code": {"type": "string"}},
                "required": ["account_code"],
            },
        }
    ]
    messages = [{"role": "user", "content": "What is the balance of account 1000?"}]

    count = client.messages.count_tokens(
        model=MODEL, system=system, tools=tools, messages=messages
    )
    print("this request would use", count.input_tokens, "input tokens (an estimate, free to call)")

    info = client.models.retrieve(MODEL)  # ask the API instead of hard-coding limits
    print("model            :", info.id)
    print("context window   :", info.max_input_tokens)
    print("max output tokens:", info.max_tokens)
    if info.max_input_tokens:
        share = 100 * count.input_tokens / info.max_input_tokens
        print(f"this prompt fills {share:.3f}% of the window")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

DEMOS = {
    "parse": demo_parse,
    "json": demo_json,
    "thinking": demo_thinking,
    "cache": demo_cache,
    "image": demo_image,
    "pdf": demo_pdf,
    "citations": demo_citations,
    "files": demo_files,
    "budget": demo_budget,
    "batch": demo_batch,
}


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in (*DEMOS, "all"):
        print(__doc__)
        return 1
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env or export it first.")
        return 1

    if argv[1] == "batch":
        demo_batch(argv[2] if len(argv) > 2 else None)
    elif argv[1] == "all":
        for name, demo in DEMOS.items():
            if name != "batch":  # can take minutes: run it on its own
                demo()
    else:
        DEMOS[argv[1]]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
