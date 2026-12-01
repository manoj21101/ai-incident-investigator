# 005: stale_index scenario deferred

## Context
ADR 004 requires every fault scenario to cross a detectable-regression
threshold (recall or MRR drop >= 0.10). My first stale_index design built the
index with chunk_size=64, overlap=0 while serving expected 512/64. It produced
recall -0.036 and MRR +0.051, so it did not cross.

## Evidence
I measured ten plausible old chunk configs (probe_stale.py) with the real
MiniLM embedder. None crossed: recall drops were 0.000 to -0.036, and most
configs improved MRR. Documents are short and retrieval is scored per
document, so chunking is a weak lever on this corpus.

## Decision
Park stale_index. Keep the injector code and a mechanics test, but exclude it
from generated scenarios (DEFERRED_FAULTS). Do not lower the threshold and do
not use an unrealistic config just to make it cross.

## Revisit when
(a) the evidence includes ingestion logs, so "index built from an older
corpus snapshot" can be told apart from missing_document, and/or
(b) the corpus has longer multi-topic documents where chunking matters.