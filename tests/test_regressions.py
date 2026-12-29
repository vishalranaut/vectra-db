import unittest

from vectra_db import VectraDB


class HybridLimitTests(unittest.TestCase):
    def test_hybrid_limits_match_vector_search(self):
        db = VectraDB()
        for key in ("a", "b"):
            db.upsert(key, [1.0, 0.0], text="example")
        for limit in (-1, 0):
            hits = db.search_hybrid(query_vector=[1.0, 0.0], query_text="example", k=limit)
            self.assertEqual(hits, [])
        with self.assertRaises(ValueError):
            db.search_hybrid(query_vector=[1.0, 0.0], query_text="example", rrf_k=-1)

