"""BM25 retrieval over the same chunks, implemented from the formula (no external BM25 library).

score(q, d) = sum over query terms t of idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
"""

import math
import re
from collections import Counter

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from retrieval import Chunk

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.docs]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        df: Counter = Counter()
        for tf in self.docs:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def _score_all(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        scores = [0.0] * len(self.chunks)
        for t in terms:
            if t not in self.idf:
                continue
            w = self.idf[t]
            for i, tf in enumerate(self.docs):
                f = tf.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                    scores[i] += w * f * (self.k1 + 1) / norm
        return scores

    def search(self, query: str, k: int = 50) -> list[tuple[Chunk, float]]:
        scores = self._score_all(query)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], scores[i]) for i in order]
