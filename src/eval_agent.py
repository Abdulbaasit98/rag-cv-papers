"""Compare the LangGraph agent with one-shot TF-IDF retrieval on the 52 questions.

Retrieval metric: chunk recall@5, meaning a chunk containing the evidence phrase is in the
final top-5 passages the answer was built from. The agent's final top-5 comes from its last
retrieval pass, so a rewrite can change what it sees.

Usage (from the repository root, needs ANTHROPIC_API_KEY):
    python src/eval_agent.py            # writes results/agent_eval.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import claude_llm, run  # noqa: E402
from evaluate import ROOT, load_chunks  # noqa: E402
from retrieval import TfidfIndex  # noqa: E402


def gold_hit(hits, question: dict) -> bool:
    return any(c.doc_id == question["doc_id"] and question["evidence"] in c.text for c, _ in hits)


def main() -> None:
    papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    index = TfidfIndex(load_chunks(papers))
    llm = claude_llm()

    rows = []
    for q in questions:
        baseline_hits = index.search(q["question"], k=5)
        state = run(q["question"], index, llm, k=5)
        rows.append({
            "question": q["question"],
            "baseline_chunk_r5": gold_hit(baseline_hits, q),
            "agent_chunk_r5": gold_hit(state["hits"], q),
            "attempts": state["attempts"],
            "trace": state["trace"],
            "answer": state["answer"],
        })
        print(f"{len(rows):2d}/{len(questions)} baseline={rows[-1]['baseline_chunk_r5']} "
              f"agent={rows[-1]['agent_chunk_r5']} attempts={rows[-1]['attempts']}", flush=True)

    n = len(rows)
    summary = {
        "questions": n,
        "baseline_chunk_recall_at_5": sum(r["baseline_chunk_r5"] for r in rows) / n,
        "agent_chunk_recall_at_5": sum(r["agent_chunk_r5"] for r in rows) / n,
        "agent_mean_attempts": sum(r["attempts"] for r in rows) / n,
        "agent_rewrites_used": sum(r["attempts"] > 1 for r in rows),
        "agent_worse_than_baseline": sum(r["baseline_chunk_r5"] and not r["agent_chunk_r5"] for r in rows),
        "agent_better_than_baseline": sum(r["agent_chunk_r5"] and not r["baseline_chunk_r5"] for r in rows),
    }
    out = ROOT / "results" / "agent_eval.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
