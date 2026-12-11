"""The fixed KL probe set of the OPSD training metrics (roadmap step 1).

Standard library only: ``plugins/cxv_opsd_metrics.py`` imports it inside the swift image. The
probe is 200 student-view prompts chosen by content hash, so the same rows give the same probe
in every run and on the host, without a seed or a stored file. Selection:

1. rows with a non-empty ``teacher_prompt`` (OPSD ``voice`` rows, spec 2.3); when no row has
   one (an SFT or smoke dataset), every row;
2. the student view only: ``messages`` as ``{"role", "content"}`` (``teacher_prompt``, ``tools``
   and lineage columns are not part of the prompt), dropping a trailing ``assistant`` turn, and
   only prompts that then end with a ``user`` turn;
3. duplicates removed, sorted by :func:`probe_key`, the first ``n`` taken.

:func:`probe_digest` names the set (logged as ``cxv.probe_sha256``) so two runs can be checked
to share a probe.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

PROBE_N = 200

Messages = list[dict[str, str]]


def student_view(row: Mapping[str, Any]) -> Messages | None:
    """``messages`` as role/content pairs, without a trailing assistant turn; None if unusable."""
    raw = row.get("messages")
    if not isinstance(raw, list) or not raw:
        return None
    msgs: Messages = []
    for m in raw:
        if not isinstance(m, Mapping):
            return None
        role, content = m.get("role"), m.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        msgs.append({"role": role, "content": content})
    if msgs[-1]["role"] == "assistant":
        msgs = msgs[:-1]
    if not msgs or msgs[-1]["role"] != "user":
        return None
    return msgs


def probe_key(messages: Sequence[Mapping[str, str]]) -> str:
    """Hex sha256 of the canonical JSON of a prompt."""
    blob = json.dumps(list(messages), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def select_probe(rows: Iterable[Mapping[str, Any]], n: int = PROBE_N) -> list[Messages]:
    """The ``n`` probe prompts (fewer when the rows have fewer usable prompts)."""
    if n < 1:
        raise ValueError(f"probe size must be at least 1, got {n}")
    rows = list(rows)
    teacher = [r for r in rows if isinstance(r.get("teacher_prompt"), str) and r["teacher_prompt"]]
    keyed: dict[str, Messages] = {}
    for row in teacher or rows:
        msgs = student_view(row)
        if msgs is not None:
            keyed.setdefault(probe_key(msgs), msgs)
    return [keyed[k] for k in sorted(keyed)[:n]]


def probe_digest(probe: Sequence[Sequence[Mapping[str, str]]]) -> str:
    """Hex sha256 naming a probe set (order-sensitive, as selected)."""
    return hashlib.sha256("\n".join(probe_key(m) for m in probe).encode()).hexdigest()


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


__all__ = [
    "PROBE_N",
    "probe_digest",
    "probe_key",
    "read_jsonl",
    "select_probe",
    "student_view",
]
