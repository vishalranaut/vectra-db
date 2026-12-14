"""From-scratch Hierarchical Navigable Small World (HNSW) ANN index."""
from __future__ import annotations

import heapq
import math
import random
from typing import Callable

from .metrics import cosine_distance


class HNSWIndex:
    """In-memory HNSW graph index supporting incremental insert, soft delete, and k-NN search."""

    def __init__(
        self,
        *,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 40,
        seed: int = 42,
        distance_fn: Callable[[list[float], list[float]], float] = cosine_distance,
    ) -> None:
        if m < 2:
            raise ValueError("m must be >= 2")
        self.m = m
        self.m_max0 = m * 2
        self.ef_construction = max(ef_construction, m)
        self.ef_search = ef_search
        self._ml = 1.0 / math.log(m)
        self._rng = random.Random(seed)
        self._dist = distance_fn

        self._vectors: dict[str, list[float]] = {}
        self._deleted: set[str] = set()
        self._levels: dict[str, int] = {}
        # layer -> node_id -> list of neighbor_ids
        self._layers: list[dict[str, list[str]]] = []
        self._entry_point: str | None = None
        self._max_level: int = -1

    def __len__(self) -> int:
        return len(self._vectors) - len(self._deleted)

    def _random_level(self) -> int:
        r = max(1e-12, self._rng.random())
        return int(-math.log(r) * self._ml)

    def _ensure_layers(self, level: int) -> None:
        while len(self._layers) <= level:
            self._layers.append({})

    def add(self, doc_id: str, vector: list[float]) -> None:
        if doc_id in self._vectors and doc_id not in self._deleted:
            self.delete(doc_id)
        self._deleted.discard(doc_id)
        self._vectors[doc_id] = list(vector)

        level = self._random_level()
        self._levels[doc_id] = level
        self._ensure_layers(level)
        for lc in range(level + 1):
            self._layers[lc].setdefault(doc_id, [])

        if self._entry_point is None:
            self._entry_point = doc_id
            self._max_level = level
            return

        curr = self._entry_point
        curr_dist = self._dist(vector, self._vectors[curr])

        # Phase 1: greedy descent from max_level down to level + 1
        for lc in range(self._max_level, level, -1):
            changed = True
            while changed:
                changed = False
                for nb in self._layers[lc].get(curr, ()):
                    d = self._dist(vector, self._vectors[nb])
                    if d < curr_dist:
                        curr_dist = d
                        curr = nb
                        changed = True

        # Phase 2: ef_construction beam search & bidirectional linking on layers <= level
        for lc in range(min(level, self._max_level), -1, -1):
            candidates = self._search_layer(vector, curr, self.ef_construction, lc)
            max_conn = self.m_max0 if lc == 0 else self.m
            neighbors = [nid for _, nid in candidates[:max_conn]]
            self._layers[lc][doc_id] = neighbors
            for nb in neighbors:
                nb_conns = self._layers[lc].setdefault(nb, [])
                if doc_id not in nb_conns:
                    nb_conns.append(doc_id)
                if len(nb_conns) > max_conn:
                    nb_vec = self._vectors[nb]
                    nb_conns.sort(key=lambda x: self._dist(nb_vec, self._vectors[x]))
                    del nb_conns[max_conn:]
            if candidates:
                curr = candidates[0][1]

        if level > self._max_level:
            self._max_level = level
            self._entry_point = doc_id

    def delete(self, doc_id: str) -> bool:
        if doc_id in self._vectors and doc_id not in self._deleted:
            self._deleted.add(doc_id)
            return True
        return False

    def _search_layer(
        self, query: list[float], entry_id: str, ef: int, layer: int
    ) -> list[tuple[float, str]]:
        d0 = self._dist(query, self._vectors[entry_id])
        visited = {entry_id}
        # min-heap of candidates to explore: (dist, id)
        candidates: list[tuple[float, str]] = [(d0, entry_id)]
        # max-heap of best results found so far: (-dist, id)
        best: list[tuple[float, str]] = [(-d0, entry_id)]

        while candidates:
            c_dist, c_id = heapq.heappop(candidates)
            worst_best_dist = -best[0][0]
            if c_dist > worst_best_dist and len(best) >= ef:
                break
            for nb in self._layers[layer].get(c_id, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                d = self._dist(query, self._vectors[nb])
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(candidates, (d, nb))
                    heapq.heappush(best, (-d, nb))
                    if len(best) > ef:
                        heapq.heappop(best)

        res = [(-neg_d, nid) for neg_d, nid in best]
        res.sort(key=lambda x: x[0])
        return res

    def search(
        self,
        query: list[float],
        k: int = 10,
        *,
        ef: int | None = None,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self._entry_point is None or k <= 0:
            return []
        curr = self._entry_point
        curr_dist = self._dist(query, self._vectors[curr])
        for lc in range(self._max_level, 0, -1):
            changed = True
            while changed:
                changed = False
                for nb in self._layers[lc].get(curr, ()):
                    d = self._dist(query, self._vectors[nb])
                    if d < curr_dist:
                        curr_dist = d
                        curr = nb
                        changed = True

        ef_val = max(ef or self.ef_search, k)
        if allowed_ids is not None:
            ef_val = max(ef_val, len(self._vectors))
        candidates = self._search_layer(query, curr, ef_val, 0)
        results: list[tuple[str, float]] = []
        for dist, nid in candidates:
            if nid in self._deleted:
                continue
            if allowed_ids is not None and nid not in allowed_ids:
                continue
            results.append((nid, dist))
            if len(results) >= k:
                break
        return results
