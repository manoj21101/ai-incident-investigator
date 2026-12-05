from target_app.config import RagConfig
from target_app.embedder import HashingEmbedder
from target_app.index import VectorIndex

DOCS = {
    "rate-limits": "The Nimbus API allows 1200 requests per minute on the standard plan.",
    "refunds": "Refunds for one-time charges must be requested within 30 days of payment.",
    "webhooks": "Webhook deliveries are retried 5 times with exponential backoff.",
}


def make_index(config: RagConfig | None = None) -> VectorIndex:
    index = VectorIndex(HashingEmbedder(), config or RagConfig())
    index.build(DOCS)
    return index


def test_search_finds_the_right_doc():
    hits = make_index().search("how many requests per minute are allowed", k=1)
    assert hits[0].doc_id == "rate-limits"
    hits = make_index().search("refund window for one-time charges", k=1)
    assert hits[0].doc_id == "refunds"


def test_k_is_capped_and_scores_descend():
    hits = make_index().search("requests per minute", k=10)
    assert len(hits) == 3  # only 3 chunks exist
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_is_deterministic():
    a = make_index().search("webhook retries", k=3)
    b = make_index().search("webhook retries", k=3)
    assert [(h.chunk_id, h.score) for h in a] == [(h.chunk_id, h.score) for h in b]


def test_smaller_chunks_make_more_chunks():
    small = make_index(RagConfig().variant(chunk_size=64, chunk_overlap=8))
    assert small.chunk_count > make_index().chunk_count
