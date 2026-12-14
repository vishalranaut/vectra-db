# Architecture Overview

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

- **HNSW**: Multi-layer navigable small-world graph with greedy upper-layer descent and `ef_search` beam search at layer 0.
- **BM25**: Inverted posting lists with length-normalized term frequency scoring.
- **WAL**: Per-record CRC32 framing ensures torn tail writes from crashes are discarded without losing prior committed records.
