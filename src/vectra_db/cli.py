"""CLI for VectraDB."""
from __future__ import annotations

import argparse
import json
import sys

from .engine import VectraDB


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vectra-db", description="Hybrid HNSW + BM25 vector engine")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health", help="Health check")
    demo_p = sub.add_parser("demo", help="Run hybrid search demo")
    demo_p.add_argument("--data-dir", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "health":
        print(json.dumps({"status": "ok", "engine": "vectra-db"}))
        return 0
    if args.cmd == "demo":
        db = VectraDB(args.data_dir)
        db.upsert("doc-1", [0.9, 0.1, 0.0], text="raft consensus leader election", metadata={"topic": "dist"})
        db.upsert("doc-2", [0.1, 0.9, 0.0], text="lsm tree compaction sstable", metadata={"topic": "storage"})
        db.upsert("doc-3", [0.85, 0.15, 0.1], text="paxos distributed consensus protocol", metadata={"topic": "dist"})
        hits = db.search_hybrid(query_vector=[0.88, 0.12, 0.0], query_text="raft consensus", k=2)
        print(json.dumps([{"id": h.doc_id, "score": round(h.score, 6), "text": h.text} for h in hits], indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
