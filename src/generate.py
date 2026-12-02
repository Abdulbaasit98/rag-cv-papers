"""Answer generation over retrieved chunks, using the Claude API.

The API key is read from the ANTHROPIC_API_KEY environment variable. It is never stored in
this repository. Put it in a local .env file (ignored by git) or export it in your shell.

Usage (from the repository root):
    export ANTHROPIC_API_KEY=...        # or set it in .env and load it yourself
    python src/generate.py "What complexity does windowed attention achieve?"
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import ROOT, load_chunks  # noqa: E402
from retrieval import TfidfIndex  # noqa: E402
import json  # noqa: E402

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
PROMPT = """Answer the question using only the passages below. Cite the passage number in brackets
after each claim, for example [2]. If the passages do not contain the answer, say so.

{passages}

Question: {question}"""


def build_prompt(question: str, hits) -> str:
    passages = "\n\n".join(f"[{i}] ({c.doc_id}) {c.text}" for i, (c, _) in enumerate(hits, 1))
    return PROMPT.format(passages=passages, question=question)


def answer(question: str, k: int = 5) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set. Export it in your shell or put it in .env.")
    import anthropic  # imported here so retrieval works without the SDK installed

    papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    index = TfidfIndex(load_chunks(papers))
    hits = index.search(question, k=k)
    client = anthropic.Anthropic(api_key=key)
    msg = client.messages.create(
        model=MODEL,
        max_tokens=600,
        messages=[{"role": "user", "content": build_prompt(question, hits)}],
    )
    # Some models return thinking blocks before the answer; keep only the text blocks.
    return "".join(block.text for block in msg.content if block.type == "text")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print(answer(" ".join(sys.argv[1:])))
