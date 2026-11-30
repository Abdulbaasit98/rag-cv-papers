"""Chunk papers into overlapping word windows and retrieve them with TF-IDF."""

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str


def normalize(text: str) -> str:
    """Collapse all whitespace (including PDF line breaks) into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(doc_id: str, text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split a document into word windows of `size` words, sharing `overlap` words.

    Any span of up to `overlap` words lies entirely inside at least one chunk,
    so evidence phrases are never cut in half at a chunk boundary.
    """
    words = normalize(text).split(" ")
    step = size - overlap
    chunks: list[Chunk] = []
    for start in range(0, max(len(words) - overlap, 1), step):
        piece = " ".join(words[start : start + size])
        chunks.append(Chunk(doc_id, len(chunks), piece))
    return chunks


class TfidfIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 50) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([query])
        scores = linear_kernel(q, self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order]
