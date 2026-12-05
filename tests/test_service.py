import numpy as np
import pytest

from target_app.config import RagConfig
from target_app.embedder import HashingEmbedder
from target_app.eval_schema import EvalQuestion
from target_app.evaluate import evaluate_retrieval
from target_app.index import VectorIndex
from target_app.service import RagService

DOCS = {
    "zebra": "Zebra service limit: zebra requests are capped per minute and zebra clients must wait.",
    "otter": "Otter service limit: otter requests are capped per minute and otter clients must wait.",
}


def build_index(cfg: RagConfig) -> VectorIndex:
    index = VectorIndex(HashingEmbedder(), cfg)
    index.build(DOCS)
    return index


def test_index_hash_ignores_serving_only_knobs():
    base = RagConfig()
    assert base.index_hash() == base.variant(top_k=1).index_hash()
    assert base.config_hash() != base.variant(top_k=1).config_hash()
    assert base.index_hash() != base.variant(chunk_size=128).index_hash()
    assert base.index_hash() != base.variant(chunk_overlap=0).index_hash()


def test_manifest_records_index_hash():
    cfg = RagConfig().variant(top_k=1)
    assert build_index(cfg).manifest.built_with_index_hash == RagConfig().index_hash()


def test_service_uses_its_own_serving_top_k():
    index = build_index(RagConfig())  # built with top_k=5
    service = RagService(index, RagConfig().variant(top_k=1), HashingEmbedder())
    assert len(service.search("zebra requests")) == 1
    assert service.manifest is index.manifest


def test_salted_embedder_is_a_different_space_with_same_dimension():
    a, b = HashingEmbedder(), HashingEmbedder(salt="other")
    assert a.name != b.name
    va, vb = a.embed(["zebra requests"]), b.embed(["zebra requests"])
    assert va.shape == vb.shape
    assert not np.allclose(va, vb)


def test_dimension_mismatch_raises_clear_error():
    service = RagService(build_index(RagConfig()), RagConfig(), HashingEmbedder(dim=64))
    with pytest.raises(ValueError, match="dim"):
        service.search("zebra")


def test_evaluate_works_on_a_service_and_records_top_score():
    service = RagService(build_index(RagConfig()), RagConfig(), HashingEmbedder())
    q = EvalQuestion(id="q1", question="zebra requests per minute",
                     gold_doc_ids=["zebra"], gold_answer="x", kind="single_fact")
    report = evaluate_retrieval(service, [q])
    assert report.recall_at_k == 1.0
    assert report.results[0].top_score > 0.5
