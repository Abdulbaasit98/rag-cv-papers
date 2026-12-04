# RAG over computer vision papers: retrieval evaluation

A retrieval baseline over 14 computer vision papers (ResNet, ViT, Faster R-CNN, YOLO,
FPN, Mask R-CNN, DETR, ByteTrack, CLIP, Swin, NeRF, SAM, DINOv2, 3D Gaussian Splatting).
Each question names its gold paper and an evidence phrase that must appear verbatim in
that paper. A chunk counts as relevant when it contains the evidence.

This repo covers the retrieval step only. Answer generation with an LLM and LLM-as-judge
faithfulness checks come next.

## Results (TF-IDF baseline, 52 questions, 2,113 chunks)

| Metric | @1 | @3 | @5 |
|---|---|---|---|
| Paper recall (a chunk from the gold paper in top k) | 0.83 | 0.92 | 0.94 |
| Chunk recall (a chunk containing the evidence in top k) | 0.27 | 0.44 | 0.56 |

Mean reciprocal rank: 0.89 at paper level, 0.40 at chunk level.

Finding the right paper is easy. Finding the right passage inside it is the hard part.
That gap is the target for the next step: dense embeddings and a reranker.

Full per-question ranks: `results/tfidf_baseline.json`.

## BM25 vs TF-IDF (same chunks, same 52 questions)

BM25 is implemented from the formula in `src/bm25.py` with default parameters (k1=1.5, b=0.75). Run with `python src/evaluate.py bm25`.

| Retriever | Doc R@1 | Doc R@5 | Chunk R@1 | Chunk R@3 | Chunk R@5 | Chunk MRR |
|---|---|---|---|---|---|---|
| TF-IDF (bigrams) | 0.83 | 0.94 | 0.27 | 0.44 | 0.56 | 0.40 |
| BM25 (unigrams) | 0.77 | 0.96 | 0.29 | 0.52 | 0.60 | 0.44 |

Per question, BM25 ranks the evidence chunk higher in 18 questions and lower in 12.
Caveats: the gap is 2–4 questions out of 52, which is within noise. Doc R@1 is worse with BM25.
No parameter tuning was done. Any tuning would have to use held-out questions.

## Limits

- 52 questions is still a small set. The numbers are a baseline to compare against, not a
  stable benchmark. Confidence intervals are wide at this size.
- The questions were written by hand and the evidence phrases were checked against the
  paper text. Questions may overlap in wording with their evidence, which makes them
  easier than real user questions.
- Only lexical retrieval (TF-IDF) is measured so far.

## Reproduce

```bash
pip install -r requirements.txt

# 1. Put the PDFs in pdfs/ (not committed: they are copyrighted).
python scripts/extract_text.py     # PDFs -> corpus/*.txt (needs poppler's pdftotext)

# 2. Evaluate.
python src/evaluate.py
```

## Layout

- `data/papers.json`: paper ids, file stems and titles.
- `data/questions.json`: question, gold paper id and evidence phrase.
- `src/retrieval.py`: chunking (120-word windows, 30-word overlap) and TF-IDF search.
- `src/evaluate.py`: validates that every evidence phrase exists, then computes the metrics.
