# ADR 0001: Reciprocal Rank Fusion (RRF) for Hybrid Search

## Status
Accepted

## Context
Dense cosine similarity and BM25 scores live on incompatible numerical scales. Linearly combining raw scores requires dataset-specific weight tuning.

## Decision
Use Reciprocal Rank Fusion (`1 / (60 + rank)`) to combine HNSW dense rankings and BM25 lexical rankings.

## Consequences
Score-scale invariance across heterogeneous corpora without manual normalization, at the cost of ignoring large score margins within a single modality.
