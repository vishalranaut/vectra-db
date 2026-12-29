"""VectraDB hybrid search engine combining HNSW, BM25, RRF, and WAL persistence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bm25 import BM25Index
from .hnsw import HNSWIndex
from .wal import WriteAheadLog


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]


class VectraDB:
    """Embeddable hybrid vector + lexical search engine with WAL recovery."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 40,
    ) -> None:
        self._m = m
        self._ef_c = ef_construction
        self._ef_s = ef_search
        self._hnsw = HNSWIndex(m=m, ef_construction=ef_construction, ef_search=ef_search)
        self._bm25 = BM25Index()
        self._docs: dict[str, tuple[list[float], str, dict[str, Any]]] = {}
        self._wal: WriteAheadLog | None = None
        if data_dir is not None:
            self._wal = WriteAheadLog(Path(data_dir) / "vectra.wal")
            self._recover()

    def _recover(self) -> None:
        assert self._wal is not None
        for op, payload in self._wal.iter_valid_records():
            if op == "UPSERT":
                self._apply_upsert(
                    payload["doc_id"],
                    payload["vector"],
                    payload.get("text", ""),
                    payload.get("metadata", {}),
                )
            elif op == "DELETE":
                self._apply_delete(payload["doc_id"])

    def _apply_upsert(
        self, doc_id: str, vector: list[float], text: str, metadata: dict[str, Any]
    ) -> None:
        self._docs[doc_id] = (list(vector), text, dict(metadata))
        self._hnsw.add(doc_id, vector)
        self._bm25.add(doc_id, text)

    def _apply_delete(self, doc_id: str) -> None:
        self._docs.pop(doc_id, None)
        self._hnsw.delete(doc_id)
        self._bm25.delete(doc_id)

    def upsert(
        self,
        doc_id: str,
        vector: list[float],
        *,
        text: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        meta = dict(metadata or {})
        if self._wal is not None:
            self._wal.append(
                "UPSERT",
                {"doc_id": doc_id, "vector": list(vector), "text": text, "metadata": meta},
            )
        self._apply_upsert(doc_id, vector, text, meta)

    def delete(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        if self._wal is not None:
            self._wal.append("DELETE", {"doc_id": doc_id})
        self._apply_delete(doc_id)
        return True

    def compact(self) -> int:
        """Rebuild HNSW graph without tombstones and compact WAL."""
        self._hnsw = HNSWIndex(m=self._m, ef_construction=self._ef_c, ef_search=self._ef_s)
        records: list[tuple[str, dict[str, Any]]] = []
        for doc_id, (vec, text, meta) in self._docs.items():
            self._hnsw.add(doc_id, vec)
            records.append(
                ("UPSERT", {"doc_id": doc_id, "vector": vec, "text": text, "metadata": meta})
            )
        if self._wal is not None:
            self._wal.rewrite(records)
        return len(self._docs)

    def _filter_ids(self, where: dict[str, Any] | None) -> set[str] | None:
        if not where:
            return None
        return {
            doc_id
            for doc_id, (_, _, meta) in self._docs.items()
            if all(meta.get(k) == v for k, v in where.items())
        }

    def search_vector(
        self, query_vector: list[float], k: int = 10, *, where: dict[str, Any] | None = None
    ) -> list[SearchHit]:
        allowed = self._filter_ids(where)
        hits = self._hnsw.search(query_vector, k=k, allowed_ids=allowed)
        return [
            SearchHit(doc_id=did, score=1.0 - dist, text=self._docs[did][1], metadata=self._docs[did][2])
            for did, dist in hits
            if did in self._docs
        ]

    def search_hybrid(
        self,
        *,
        query_vector: list[float],
        query_text: str,
        k: int = 10,
        rrf_k: int = 60,
        where: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Fuse HNSW dense rankings and BM25 lexical rankings using Reciprocal Rank Fusion."""
        allowed = self._filter_ids(where)
        if k <= 0:
            return []
        if rrf_k < 0:
            raise ValueError("rrf_k must be nonnegative")
        fetch_k = max(k * 3, 20)
        vec_hits = self._hnsw.search(query_vector, k=fetch_k, allowed_ids=allowed)
        lex_hits = self._bm25.search(query_text, k=fetch_k, allowed_ids=allowed)

        rrf_scores: dict[str, float] = {}
        for rank, (did, _) in enumerate(vec_hits, start=1):
            rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (did, _) in enumerate(lex_hits, start=1):
            rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [
            SearchHit(doc_id=did, score=score, text=self._docs[did][1], metadata=self._docs[did][2])
            for did, score in ordered
            if did in self._docs
        ]
