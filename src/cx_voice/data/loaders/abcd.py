"""ABCD (asappresearch/abcd, ``data/abcd_v1.1.json.gz``).

The file is one JSON object ``{train, dev, test}`` of dialogues (about 120 MB unpacked, so it
is read whole). It is downloaded once from a pinned commit into ``$HF_HOME/cx-voice/abcd``.

- ``original`` is a list of ``[speaker, text]`` with speaker ``agent``, ``customer`` or
  ``action``. ``action`` entries (what the agent did in the tools) become ``tool`` turns; when
  the aligned ``delexed`` entry exists its action name and values go in ``Turn.action``.
- ``intent`` is ``<flow>/<subflow>`` from the scenario; ``flow`` and ``subflow`` and the
  original ``split`` are also in ``meta``. The scenario (fake customer and order data) is not kept.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Turn, TurnRole
from cx_voice.data.loaders.base import LoaderError, build

PINNED_COMMIT = "0548f35968a93f407035bc0c8a6334c6cf5d07ef"
DATA_PATH = "data/abcd_v1.1.json.gz"
EXPECTED_SHA256 = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
SPLITS = ("train", "dev", "test")
_ROLES: dict[str, TurnRole] = {"agent": "agent", "customer": "customer", "action": "tool"}


def raw_url(cfg: SourceConfig) -> str:
    if cfg.url is None:
        raise LoaderError("source 'abcd' needs url in its config")
    repo = urlsplit(cfg.url).path.strip("/").removesuffix(".git")
    return f"https://raw.githubusercontent.com/{repo}/{PINNED_COMMIT}/{DATA_PATH}"


def cache_path() -> Path:
    home = os.environ.get("HF_HOME") or str(Path("~/.cache/huggingface").expanduser())
    return Path(home) / "cx-voice" / "abcd" / PINNED_COMMIT / "abcd_v1.1.json.gz"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str = EXPECTED_SHA256) -> Path:
    """Fetch ``url`` to ``dest`` unless cached; check its sha256; never leave a ``.part`` file."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310
            shutil.copyfileobj(resp, out)
        if _sha256(tmp) != sha256:
            raise LoaderError(f"sha256 mismatch for {url}: the pinned file changed")
        tmp.replace(dest)
    except OSError as e:
        raise LoaderError(f"cannot download {url}: {type(e).__name__}: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def fetch_rows(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
    """Dialogues of every split, each tagged with its ``split``."""
    path = download(raw_url(cfg), cache_path())
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    for split in SPLITS:
        for dialogue in data.get(split, []):
            yield {**dialogue, "split": split}


def _action(delexed: dict[str, Any] | None) -> dict[str, Any] | None:
    targets = (delexed or {}).get("targets")
    if not targets or targets[2] is None:
        return None
    return {"name": targets[2], "values": targets[3]}


def parse_turns(row: dict[str, Any]) -> list[Turn]:
    original: list[list[str]] = row["original"]
    delexed: list[dict[str, Any]] = row.get("delexed") or []
    aligned = len(delexed) == len(original)
    turns: list[Turn] = []
    for i, (speaker, text) in enumerate(original):
        role = _ROLES.get(speaker)
        if role is None:
            continue
        action = _action(delexed[i]) if aligned and role == "tool" else None
        turns.append(Turn(role=role, text=text, action=action))
    return turns


def to_conversation(row: dict[str, Any], cfg: SourceConfig) -> Conversation | None:
    scenario = row.get("scenario") or {}
    flow, subflow = scenario.get("flow"), scenario.get("subflow")
    return build(
        "abcd",
        str(row["convo_id"]),
        cfg,
        parse_turns(row),
        intent=f"{flow}/{subflow}" if flow and subflow else flow,
        meta={
            "flow": flow,
            "subflow": subflow,
            "split": row.get("split"),
            "git_commit": PINNED_COMMIT,
        },
    )


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    for row in fetch_rows(cfg):
        conv = to_conversation(row, cfg)
        if conv is not None:
            yield conv
