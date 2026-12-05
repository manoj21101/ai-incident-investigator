from .config import RagConfig
from .embedder import Embedder
from .index import IndexManifest, RetrievalHit, VectorIndex


class RagService:
    """A deployed retriever: an index, the config it serves with, and the
    embedder used for incoming queries. Faults live in the gaps between these."""

    def __init__(self, index: VectorIndex, serving_config: RagConfig, query_embedder: Embedder):
        self.index = index
        self.config = serving_config
        self.query_embedder = query_embedder

    @property
    def manifest(self) -> IndexManifest:
        return self.index.manifest

    @property
    def chunk_count(self) -> int:
        return self.index.chunk_count

    def search(self, query: str, k: int | None = None) -> list[RetrievalHit]:
        vector = self.query_embedder.embed([query])
        return self.index.search_vector(vector, k or self.config.top_k)
