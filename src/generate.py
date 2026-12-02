"""Answer generation over retrieved chunks, using the Claude API.

The API key is read from the ANTHROPIC_API_KEY environment variable. It is never stored in
this repository. Put it in a local .env file (ignored by git) or export it in your shell.

Usage (from the repository root):
    export ANTHROPIC_API_KEY=...        # or set it in .env and load it yourself
    python src/generate.py "What complexity does windowed attention achieve?"
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import ROOT, load_chunks  # noqa: E402
from retrieval import TfidfIndex  # noqa: E402

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
PROMPT = """Answer the question using only the passages below. Cite the passage number in brackets
after each claim, for example [2]. If the passages do not contain the answer, say so.

{passages}

Question: {question}"""


def client():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set. Export it in your shell or put it in .env.")
    import anthropic  # imported here so retrieval works without the SDK installed

    return anthropic.Anthropic(api_key=key)


def text_of(msg) -> str:
    """Keep only text blocks; the model may return thinking blocks before the answer."""
    return "".join(block.text for block in msg.content if block.type == "text")


def format_passages(hits) -> str:
    return "\n\n".join(f"[{i}] ({c.doc_id}) {c.text}" for i, (c, _) in enumerate(hits, 1))


def build_prompt(question: str, hits) -> str:
    return PROMPT.format(passages=format_passages(hits), question=question)


def generate(question: str, k: int = 5):
    """Return (answer_text, hits) so callers can check the answer against its passages."""
    api = client()
    papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    hits = TfidfIndex(load_chunks(papers)).search(question, k=k)
    msg = api.messages.create(
        model=MODEL,
        max_tokens=600,
        messages=[{"role": "user", "content": build_prompt(question, hits)}],
    )
    return text_of(msg), hits


def answer(question: str, k: int = 5) -> str:
    return generate(question, k)[0]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print(answer(" ".join(sys.argv[1:])))
