from collections import Counter

import faiss
import numpy as np
from pydantic import BaseModel

from .chunker import Chunk, chunk_text
from .config import RagConfig
from .embedder import Embedder


class RetrievalHit(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    text: str


class IndexManifest(BaseModel):
    built_with_config_hash: str
    built_with_index_hash: str
    embedder_name: str
    doc_ids: list[str]
    chunk_count: int
    chunks_per_doc: dict[str, int]


class VectorIndex:
    def __init__(self, embedder: Embedder, config: RagConfig):
        self._embedder = embedder
        self._config = config
        self._chunks: list[Chunk] = []
        self._index = None
        self._manifest: IndexManifest | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def config(self) -> RagConfig:
        return self._config

    @property
    def manifest(self) -> IndexManifest:
        if self._manifest is None:
            raise RuntimeError("call build() first")
        return self._manifest

    def build(self, docs: dict[str, str]) -> None:
        chunks: list[Chunk] = []
        for doc_id in sorted(docs):  # sorted => deterministic order
            chunks.extend(
                chunk_text(
                    doc_id,
                    docs[doc_id],
                    self._config.chunk_size,
                    self._config.chunk_overlap,
                )
            )
        if not chunks:
            raise ValueError("no chunks produced from the given documents")
        vectors = self._embedder.embed([c.text for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self._chunks, self._index = chunks, index
        self._manifest = IndexManifest(
            built_with_config_hash=self._config.config_hash(),
            built_with_index_hash=self._config.index_hash(),
            embedder_name=getattr(self._embedder, "name", type(self._embedder).__name__),
            doc_ids=sorted({c.doc_id for c in chunks}),
            chunk_count=len(chunks),
            chunks_per_doc=dict(Counter(c.doc_id for c in chunks)),
        )

    def search_vector(self, vector: np.ndarray, k: int) -> list[RetrievalHit]:
        """Search with an already-embedded query (lets a service choose its own embedder)."""
        if self._index is None:
            raise RuntimeError("call build() before search()")
        if vector.shape[1] != self._index.d:
            raise ValueError(
                f"query dim {vector.shape[1]} does not match index dim {self._index.d}"
            )
        k = min(k, len(self._chunks))
        scores, ids = self._index.search(vector, k)
        hits = []
        for score, i in zip(scores[0], ids[0]):
            if i == -1:
                continue
            chunk = self._chunks[i]
            hits.append(
                RetrievalHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    score=float(score),
                    text=chunk.text,
                )
            )
        return hits

    def search(self, query: str, k: int | None = None) -> list[RetrievalHit]:
        vector = self._embedder.embed([query])
        return self.search_vector(vector, k or self._config.top_k)
