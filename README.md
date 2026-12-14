# vectra-db

Embeddable hybrid vector + BM25 search engine featuring a from-scratch HNSW index and CRC32 WAL persistence.

## Problem Statement

Prototyping hybrid semantic + lexical retrieval locally often forces teams to spin up heavyweight external vector databases or settle for brute-force cosine scans that lose durability on process restarts.

## Why This Project Exists

`vectra-db` provides an embeddable, zero-dependency Python 3.12 hybrid search engine combining a Hierarchical Navigable Small World (HNSW) graph index, a BM25 inverted index, Reciprocal Rank Fusion (RRF), metadata filtering, and a crash-safe CRC32 Write-Ahead Log.

## Key Features

- **From-Scratch HNSW Index**: Multi-layer navigable small-world graph with configurable `m`, `ef_construction`, `ef_search`, and soft-delete tombstones.
- **BM25 Inverted Index**: Length-normalized lexical scoring with incremental document updates and deletions.
- **Reciprocal Rank Fusion (RRF)**: Score-scale-invariant fusion of dense vector and lexical rankings.
- **Crash-Safe WAL & Compaction**: Every mutation is CRC32-framed and fsynced; truncated or corrupt tail lines are safely discarded on recovery.

## Architecture Diagram

```mermaid
flowchart TB
    API[VectraDB API / CLI] --> WAL[CRC32 Write-Ahead Log]
    API --> Filter[Metadata Filter Set]
    API --> HNSW[HNSW Multi-Layer Graph]
    API --> BM25[BM25 Inverted Index]
    HNSW --> RRF[Reciprocal Rank Fusion]
    BM25 --> RRF
    Filter --> HNSW
    Filter --> BM25
```

## How It Works Internally

1. `upsert()` appends a CRC32-framed `UPSERT` record to `vectra.wal` (when `data_dir` is set), inserts the vector into the HNSW multi-layer graph, and indexes terms in `BM25Index`.
2. `search_hybrid()` filters candidate IDs via metadata predicates, retrieves top candidates from both HNSW and BM25, and merges them via `1 / (rrf_k + rank)`.
3. `compact()` rebuilds the HNSW graph without tombstones and atomically replaces `vectra.wal`.

## Technology Stack

- Python 3.12+ (zero external runtime dependencies)
- Docker / Docker Compose

## Quick Start

```bash
PYTHONPATH=src python -m vectra_db.cli demo
```

## Installation

```bash
pip install -e .
```

## Configuration

See [`.env.example`](.env.example) for `VECTRA_DATA_DIR`, `VECTRA_HNSW_M`, `VECTRA_EF_CONSTRUCTION`, and `VECTRA_EF_SEARCH`.

## Usage Examples

```python
from vectra_db import VectraDB

db = VectraDB("./data")
db.upsert("doc-1", [0.9, 0.1, 0.0], text="raft consensus", metadata={"topic": "dist"})
hits = db.search_hybrid(query_vector=[0.88, 0.12, 0.0], query_text="raft", k=5)
```

## API Reference

- `VectraDB(data_dir=None, m=16, ef_construction=64, ef_search=40)`
- `upsert(doc_id, vector, text="", metadata=None)`
- `delete(doc_id) -> bool`
- `compact() -> int`
- `search_vector(query_vector, k=10, where=None) -> list[SearchHit]`
- `search_hybrid(query_vector, query_text, k=10, rrf_k=60, where=None) -> list[SearchHit]`

## Testing Instructions

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Performance Benchmarks

Measured locally on Python 3.12 (`benchmarks/bench_vectra.py`, 1,000 × 32D normalized vectors, `m=16`, `ef_construction=48`, `ef_search=32`):

- **Index build**: `1,000` vectors in `6233.1 ms` (`160 vec/s`)
- **Top-10 HNSW search**: `100` queries in `283.1 ms` (`353 QPS`)

## Design Decisions & Engineering Trade-offs

- **RRF over weighted linear combination** ([ADR 0001](docs/adr/0001-rrf-fusion.md)): Eliminates score-scale calibration between cosine distance and BM25.
- **Pure Python HNSW**: Maximizes portability and inspectability; raw indexing throughput trades off against C/Rust SIMD kernels.

## Known Limitations

- In-memory index requires RAM proportional to vector count; no disk-paged HNSW yet.

## Roadmap

- Product Quantization (PQ8) compression
- Optional NumPy/Rust acceleration backend

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
