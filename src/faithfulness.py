"""Faithfulness check for generated answers.

For a fixed sample of questions, generate an answer from the top-5 passages, then ask Claude to
split the answer into claims and say whether the passages it cites support each claim.

A claim is "faithful" when the judge marks it supported and it cites at least one passage that
exists in the retrieved set. Results are written to results/faithfulness.json.

Usage (from the repository root, needs ANTHROPIC_API_KEY):
    python src/faithfulness.py [N]     # N questions, default 12
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import ROOT  # noqa: E402
from generate import MODEL, client, format_passages, generate, text_of  # noqa: E402

JUDGE = """You are checking whether an answer is faithful to the numbered passages it cites.

Split the answer into atomic factual claims. For each claim, list the passage numbers it cites
and say whether those passages actually support it.

Return only JSON of this form, with no other text:
{{"claims": [{{"claim": "...", "cites": [1], "supported": true}}]}}

Passages:
{passages}

Answer:
{answer}"""


def judge(answer_text: str, hits) -> list[dict]:
    msg = client().messages.create(
        model=MODEL,
        max_tokens=2000,
        messages=[
            {
                "role": "user",
                "content": JUDGE.format(passages=format_passages(hits), answer=answer_text),
            }
        ],
    )
    raw = text_of(msg)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"judge returned no JSON: {raw[:200]!r}")
    claims = json.loads(raw[start : end + 1])["claims"]
    for c in claims:
        c["cites"] = [int(n) for n in c.get("cites", [])]
    return claims


def is_faithful(claim: dict, k: int) -> bool:
    return (
        claim.get("supported") is True
        and bool(claim["cites"])
        and all(1 <= n <= k for n in claim["cites"])
    )


def score(claims: list[dict], k: int) -> dict:
    return {
        "claims": len(claims),
        "faithful": sum(is_faithful(c, k) for c in claims),
        "cited": sum(bool(c["cites"]) for c in claims),
        "flagged": [c["claim"] for c in claims if not is_faithful(c, k)],
    }


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    questions = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    sample = random.Random(0).sample(questions, n)

    rows = []
    for q in sample:
        text, hits = generate(q["question"])
        s = score(judge(text, hits), k=len(hits))
        rows.append({"question": q["question"], "answer": text, **s})
        print(f"{s['faithful']}/{s['claims']} faithful  {q['question']}")

    total = sum(r["claims"] for r in rows)
    summary = {
        "questions": n,
        "claims": total,
        "faithful_share": round(sum(r["faithful"] for r in rows) / total, 3) if total else None,
        "cited_share": round(sum(r["cited"] for r in rows) / total, 3) if total else None,
    }
    print(json.dumps(summary, indent=2))
    for r in rows:
        for claim in r["flagged"]:
            print(f"  FLAGGED: {claim}")

    out = ROOT / "results" / "faithfulness.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
