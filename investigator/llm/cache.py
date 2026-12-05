import hashlib
import json
import os
import tempfile
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from .types import LLMRequest, ProviderResponse


class CacheMode(StrEnum):
    READ_WRITE = "read_write"  # use the cache on a hit, call the provider and store on a miss
    REPLAY = "replay"          # cache only: a miss is an error (reproducible, free, offline)
    RECORD = "record"          # always call the provider and overwrite the cache


class CacheMiss(RuntimeError):
    pass


class CacheEntry(BaseModel):
    key: str
    provider: str
    run_index: int
    namespace: str
    request: LLMRequest
    response: ProviderResponse
    latency_s: float


def cache_key(
    provider: str, request: LLMRequest, run_index: int = 0, namespace: str = ""
) -> str:
    """Hash of everything that can change the answer. Never includes API keys.
    run_index lets repeated samples of the same prompt be recorded separately."""
    blob = json.dumps(
        {
            "provider": provider,
            "request": request.model_dump(),
            "run_index": run_index,
            "namespace": namespace,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class DiskCache:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> CacheEntry | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return CacheEntry.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            return None  # a corrupt entry is treated as a miss

    def put(self, entry: CacheEntry) -> None:
        path = self._path(entry.key)
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(entry.model_dump_json(indent=2))
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written entry
