"""Tests for VectraDB HNSW, BM25, RRF hybrid search, metadata filtering, and WAL recovery."""
import math
import random
import tempfile
import unittest
from pathlib import Path

from vectra_db import VectraDB, cosine_distance


def rand_vec(rng: random.Random, dim: int) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class TestVectraDB(unittest.TestCase):
    def test_hnsw_recall_against_brute_force(self) -> None:
        rng = random.Random(123)
        dim = 16
        db = VectraDB(m=12, ef_construction=80, ef_search=64)
        dataset = {f"d{i}": rand_vec(rng, dim) for i in range(200)}
        for did, vec in dataset.items():
            db.upsert(did, vec, text=f"document {did}")

        recalls = []
        for _ in range(15):
            q = rand_vec(rng, dim)
            exact = sorted(dataset.keys(), key=lambda k: cosine_distance(q, dataset[k]))[:10]
            approx = [h.doc_id for h in db.search_vector(q, k=10)]
            recalls.append(len(set(exact) & set(approx)) / 10.0)

        avg_recall = sum(recalls) / len(recalls)
        self.assertGreaterEqual(avg_recall, 0.85, f"Recall@10 too low: {avg_recall}")

    def test_hybrid_rrf_and_metadata_filter(self) -> None:
        db = VectraDB()
        db.upsert("a", [1.0, 0.0], text="raft consensus log replication", metadata={"lang": "rust"})
        db.upsert("b", [0.95, 0.05], text="paxos consensus state machine", metadata={"lang": "go"})
        db.upsert("c", [0.0, 1.0], text="raft consensus safety proof", metadata={"lang": "rust"})

        hits = db.search_hybrid(
            query_vector=[0.98, 0.02],
            query_text="raft consensus",
            k=2,
            where={"lang": "rust"},
        )
        self.assertEqual([h.doc_id for h in hits], ["a", "c"])

    def test_wal_crash_recovery_with_truncated_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = VectraDB(tmp)
            db.upsert("k1", [1.0, 0.0], text="hello world")
            db.upsert("k2", [0.0, 1.0], text="vector index")
            db.delete("k1")

            # Simulate torn write at end of WAL
            wal_file = Path(tmp) / "vectra.wal"
            with wal_file.open("a", encoding="utf-8") as fh:
                fh.write("deadbeef|{\"op\":\"UPSERT\",\"payload\":{\"corrupt\":")

            recovered = VectraDB(tmp)
            hits = recovered.search_vector([0.0, 1.0], k=5)
            self.assertEqual([h.doc_id for h in hits], ["k2"])

            count = recovered.compact()
            self.assertEqual(count, 1)
            recovered2 = VectraDB(tmp)
            self.assertEqual(len(recovered2.search_vector([0.0, 1.0], k=5)), 1)


if __name__ == "__main__":
    unittest.main()
