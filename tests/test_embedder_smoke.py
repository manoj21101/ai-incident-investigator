from target_app.embedder import SentenceTransformerEmbedder


def test_real_embedder_shape_and_similarity_order():
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    v = embedder.embed(
        ["refund policy", "how do I get my money back", "webhook retry schedule"]
    )
    assert v.shape == (3, 384)
    assert v[0] @ v[1] > v[0] @ v[2]  # refund is closer to money-back than to webhooks
