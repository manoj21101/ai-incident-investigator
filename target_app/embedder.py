import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, revision: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = f"{model_name}@{revision or 'unpinned'}"
        self._model = SentenceTransformer(model_name, revision=revision)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        return vectors.astype("float32")


class HashingEmbedder:
    """Fast deterministic fake embedder for tests (bag of hashed words).

    A different salt gives a different, incompatible vector space with the
    same dimension, which lets tests simulate an embedding-model mismatch.
    """

    def __init__(self, dim: int = 256, salt: str = ""):
        self.dim = dim
        self.salt = salt
        self.name = f"hashing-{dim}" + (f"-{salt}" if salt else "")

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                key = (self.salt + token).encode()
                bucket = int(hashlib.md5(key).hexdigest(), 16) % self.dim
                out[i, bucket] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms
