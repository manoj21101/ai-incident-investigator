import pytest
from pydantic import ValidationError

from target_app.config import RagConfig


def test_defaults_are_valid():
    RagConfig()


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValidationError):
        RagConfig(chunk_size=128, chunk_overlap=128)


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        RagConfig(chunksize=256)


def test_config_is_frozen():
    cfg = RagConfig()
    with pytest.raises(ValidationError):
        cfg.top_k = 3


def test_hash_is_stable_and_sensitive():
    assert RagConfig().config_hash() == RagConfig().config_hash()
    assert RagConfig().config_hash() != RagConfig(top_k=3).config_hash()