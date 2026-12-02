"""Retrieval evaluation on the CV-paper question set.

Each question names the paper it is about and an evidence phrase that must appear
verbatim in that paper. A chunk is "relevant" when it contains the evidence phrase.

Metrics (computed per question, then averaged):
  - doc Recall@k:   a chunk from the gold paper appears in the top k
  - chunk Recall@k: a chunk containing the evidence appears in the top k
  - MRR (chunk):    1 / rank of the first relevant chunk (0 if not in top 50)

Run from the repository root:
    python src/evaluate.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval import TfidfIndex, chunk_text, normalize  # noqa: E402
from bm25 import BM25Index  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
KS = (1, 3, 5)


def load_chunks(papers: list[dict]):
    chunks = []
    for paper in papers:
        path = ROOT / "corpus" / f"{paper['stem']}.txt"
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks.extend(chunk_text(paper["id"], text))
    return chunks


def validate(questions: list[dict], chunks) -> list[str]:
    """Every evidence phrase must occur in its gold paper, or the question is invalid."""
    errors = []
    by_doc: dict[str, str] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, "")
    for q in questions:
        gold = [c for c in chunks if c.doc_id == q["doc_id"] and q["evidence"] in c.text]
        if not gold:
            errors.append(f"evidence not found in {q['doc_id']}: {q['evidence']!r}")
    return errors


def main() -> None:
    papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))

    chunks = load_chunks(papers)
    errors = validate(questions, chunks)
    if errors:
        print("Invalid questions:")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)

    retriever = sys.argv[1] if len(sys.argv) > 1 else "tfidf"
    index = BM25Index(chunks) if retriever == "bm25" else TfidfIndex(chunks)
    doc_hits = {k: 0 for k in KS}
    chunk_hits = {k: 0 for k in KS}
    doc_mrr = chunk_mrr = 0.0
    per_question = []

    for q in questions:
        ranked = index.search(q["question"], k=50)
        gold_ids = {
            (c.doc_id, c.index)
            for c in chunks
            if c.doc_id == q["doc_id"] and q["evidence"] in c.text
        }

        doc_rank = next((r for r, (c, _) in enumerate(ranked, 1) if c.doc_id == q["doc_id"]), None)
        chunk_rank = next(
            (r for r, (c, _) in enumerate(ranked, 1) if (c.doc_id, c.index) in gold_ids), None
        )

        for k in KS:
            doc_hits[k] += doc_rank is not None and doc_rank <= k
            chunk_hits[k] += chunk_rank is not None and chunk_rank <= k
        doc_mrr += 1 / doc_rank if doc_rank else 0.0
        chunk_mrr += 1 / chunk_rank if chunk_rank else 0.0

        per_question.append(
            {
                "question": q["question"],
                "doc_id": q["doc_id"],
                "doc_rank": doc_rank,
                "chunk_rank": chunk_rank,
            }
        )

    n = len(questions)
    summary = {
        "questions": n,
        "chunks": len(chunks),
        "doc_recall": {f"@{k}": round(doc_hits[k] / n, 3) for k in KS},
        "chunk_recall": {f"@{k}": round(chunk_hits[k] / n, 3) for k in KS},
        "doc_mrr": round(doc_mrr / n, 3),
        "chunk_mrr": round(chunk_mrr / n, 3),
    }

    print(json.dumps(summary, indent=2))
    print()
    for row in per_question:
        print(
            f"doc_rank={str(row['doc_rank']):>4}  chunk_rank={str(row['chunk_rank']):>4}  "
            f"[{row['doc_id']}] {row['question']}"
        )

    out = ROOT / "results" / ("tfidf_baseline.json" if retriever == "tfidf" else f"{retriever}_baseline.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "per_question": per_question}, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
