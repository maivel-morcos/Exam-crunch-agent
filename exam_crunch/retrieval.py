"""Lexical retrieval over slide chunks (TF-IDF). No embedding API needed, and
technical vocabulary (equation names, component names) matches well lexically."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schemas import Chunk


class SlideIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = [c for c in chunks if c.kind == "slide"]
        self.by_id = {c.id: c for c in self.chunks}
        self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                    min_df=1)
        texts = [c.text for c in self.chunks] or ["empty"]
        self._matrix = self._vec.fit_transform(texts)

    def search(self, query: str, k: int = 6, restrict_to: set[str] | None = None) -> list[Chunk]:
        if not self.chunks:
            return []
        scores = cosine_similarity(self._vec.transform([query]), self._matrix)[0]
        order = scores.argsort()[::-1]
        hits = [self.chunks[i] for i in order
                if restrict_to is None or self.chunks[i].id in restrict_to]
        return hits[:k]

    def similarity(self, a: str, b: str) -> float:
        m = self._vec.transform([a, b])
        return float(cosine_similarity(m[0], m[1])[0, 0])
