"""Lineage record for every model card, MLflow run and registry version (NFR-1, NFR-2)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

UNKNOWN = "unknown"


def config_hash(config: Mapping[str, Any]) -> str:
    """sha256 (first 16 hex) of the canonical JSON of the resolved swift YAML mapping."""
    blob = json.dumps(config, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class LineageRecord(BaseModel, frozen=True):
    dataset_repo: str
    dataset_revision: str
    base_model: str
    base_revision: str
    config_hash: str
    ms_swift_commit: str = UNKNOWN
    image_digest: str = UNKNOWN
    seed: int
    git_sha: str = UNKNOWN
    git_dirty: bool = True

    def to_params(self) -> dict[str, str]:
        """Flat string dict for ``mlflow.log_params``."""
        return {f"lineage.{k}": str(v) for k, v in self.model_dump().items()}

    def to_markdown(self) -> str:
        commit = f"`{self.git_sha}`" + (" (dirty)" if self.git_dirty else "")
        rows = [
            ("Dataset", f"`{self.dataset_repo}` @ `{self.dataset_revision}`"),
            ("Base model", f"`{self.base_model}` @ `{self.base_revision}`"),
            ("Config hash", f"`{self.config_hash}`"),
            ("ms-swift commit", f"`{self.ms_swift_commit}`"),
            ("Image digest", f"`{self.image_digest}`"),
            ("Seed", str(self.seed)),
            ("Git commit", commit),
        ]
        lines = ["## Lineage", "", "| Field | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in rows]
        return "\n".join(lines) + "\n"
