from target_app.config import RagConfig
from target_app.embedder import HashingEmbedder
from target_app.index import VectorIndex

DOCS = {"a": "x " * 200, "b": "short text"}


def test_manifest_describes_the_index():
    cfg = RagConfig().variant(chunk_size=128, chunk_overlap=16)
    index = VectorIndex(HashingEmbedder(), cfg)
    index.build(DOCS)
    m = index.manifest
    assert m.built_with_config_hash == cfg.config_hash()
    assert m.embedder_name == "hashing-256"
    assert m.doc_ids == ["a", "b"]
    assert m.chunk_count == index.chunk_count == sum(m.chunks_per_doc.values())
    assert m.chunks_per_doc["b"] == 1
    assert m.chunks_per_doc["a"] > 1
