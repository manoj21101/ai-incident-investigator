"""Agent deployment config and its change log.

Every field that can break the agent is versioned here, so an incident's evidence can include a
deploy history ("prompt support-v1 -> support-v2 at 10:02"), like a real change log.
"""
import hashlib
import json

from pydantic import BaseModel, ConfigDict

from .tools import TOOLSET_VERSION


class AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    prompt_version: str = "support-v1"
    toolset_version: str = TOOLSET_VERSION
    max_steps: int = 8
    temperature: float = 0.0
    max_tokens: int = 1024  # thinking models spend part of the budget before answering
    rag_top_k: int = 5

    def config_id(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()[:10]


class ChangeEvent(BaseModel):
    at: str          # ISO time of the deploy
    field: str       # which AgentConfig field changed
    old: str
    new: str
    note: str = ""   # free text from the deployer (untrusted, like any log line)


def diff_configs(old: AgentConfig, new: AgentConfig, at: str, note: str = "") -> list[ChangeEvent]:
    a, b = old.model_dump(), new.model_dump()
    return [ChangeEvent(at=at, field=k, old=str(a[k]), new=str(b[k]), note=note)
            for k in sorted(a) if a[k] != b[k]]
