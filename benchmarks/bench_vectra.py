"""Benchmark HNSW insertion and query latency on VectraDB."""
import math
import random
import time

from vectra_db import VectraDB


def main() -> None:
    rng = random.Random(7)
    dim = 32
    n = 1000
    db = VectraDB(m=16, ef_construction=48, ef_search=32)

    vecs = []
    for i in range(n):
        v = [rng.gauss(0, 1) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vecs.append((f"doc-{i}", [x / norm for x in v]))

    t0 = time.perf_counter()
    for did, v in vecs:
        db.upsert(did, v, text=f"sample document {did} distributed storage")
    t1 = time.perf_counter()

    queries = [vecs[i][1] for i in range(0, n, 10)]  # 100 queries
    t2 = time.perf_counter()
    for q in queries:
        db.search_vector(q, k=10)
    t3 = time.perf_counter()

    ins_s = n / (t1 - t0)
    qps = len(queries) / (t3 - t2)
    print(f"Indexed {n} x {dim}D vectors in {(t1 - t0)*1000:.1f} ms ({ins_s:.0f} vec/s) | 100 top-10 queries in {(t3 - t2)*1000:.1f} ms ({qps:.0f} QPS)")


if __name__ == "__main__":
    main()
