"""BM25 lexical inverted index."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25 inverted index with incremental add/delete."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, Counter[str]] = {}
        self._doc_lens: dict[str, int] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._total_len = 0

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._docs:
            self.delete(doc_id)
        tokens = tokenize(text)
        tf = Counter(tokens)
        self._docs[doc_id] = tf
        self._doc_lens[doc_id] = len(tokens)
        self._total_len += len(tokens)
        for term in tf:
            self._postings[term].add(doc_id)

    def delete(self, doc_id: str) -> None:
        tf = self._docs.pop(doc_id, None)
        if tf is None:
            return
        self._total_len -= self._doc_lens.pop(doc_id, 0)
        for term in tf:
            post = self._postings.get(term)
            if post is not None:
                post.discard(doc_id)
                if not post:
                    del self._postings[term]

    def search(
        self, query: str, k: int = 10, *, allowed_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:
        n_docs = len(self._docs)
        if n_docs == 0 or k <= 0:
            return []
        avg_dl = max(1.0, self._total_len / n_docs)
        q_terms = tokenize(query)
        scores: dict[str, float] = defaultdict(float)

        for term in q_terms:
            post = self._postings.get(term)
            if not post:
                continue
            df = len(post)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_id in post:
                if allowed_ids is not None and doc_id not in allowed_ids:
                    continue
                tf = self._docs[doc_id][term]
                dl = self._doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                scores[doc_id] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]
