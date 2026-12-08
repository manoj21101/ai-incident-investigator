"""The search_docs tool's backend: the v1 RAG app (MiniLM + exact FAISS) over the Nimbus docs."""
from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

import os
from pathlib import Path

from benchmark.faults import build_service
from target_app.config import RagConfig
from target_app.data import load_corpus
from target_app.embedder import Embedder, HashingEmbedder, SentenceTransformerEmbedder

from .tools import Searcher


def _minilm(cfg: RagConfig) -> Embedder:
    """Load from the local cache without the network when possible (fast, works offline)."""
    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        return SentenceTransformerEmbedder(cfg.embedding_model, cfg.embedding_revision)
    except Exception:  # not cached yet: go online once
        os.environ.pop("HF_HUB_OFFLINE")
        return SentenceTransformerEmbedder(cfg.embedding_model, cfg.embedding_revision)
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def build_searcher(root: str | Path = ".", top_k: int = 5, fake: bool = False) -> Searcher:
    cfg = RagConfig().variant(top_k=top_k)
    docs = load_corpus(Path(root) / "data/corpus")
    emb = HashingEmbedder() if fake else _minilm(cfg)
    service = build_service(docs, cfg, cfg, emb, emb)

    def search(query: str) -> list[dict]:
        return [{"doc_id": h.doc_id, "text": h.text} for h in service.search(query)]

    return search
