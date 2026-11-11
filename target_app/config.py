import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RagConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_size: int = Field(512, ge=64, le=4096)  # characters
    chunk_overlap: int = Field(64, ge=0)
    top_k: int = Field(5, ge=1, le=20)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str | None = None  # pin once looked up on HF
    llm_model: str = "TBD"  # set when we pick the free-tier provider

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        return self

    def config_hash(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    # Build a changed copy that IS re-validated (unlike model_copy).
        # Build a changed copy that IS re-validated (unlike model_copy).
    def variant(self, **changes) -> "RagConfig":
        return RagConfig(**{**self.model_dump(), **changes})
