"""MultiDoc2Dial (``https://doc2dial.github.io/multidoc2dial/``), the Phase -1 grounded corpus.

One zip (pinned by sha256) is downloaded once into ``$HF_HOME/cx-voice/multidoc2dial/<sha prefix>/``
and only three JSON members are extracted: the docs and the ``train`` / ``validation`` dialogues
(the ``test`` file is a dummy without references; ``__MACOSX/`` is ignored). Extraction never
writes outside the target directory.

- Docs: ``doc_data[domain][doc_id]`` with ``spans[id_sp]``; each span carries its section
  (``id_sec``, ``text_sec``, ``title``). One :class:`RagChunk` per ``(doc_id, id_sec)``:
  ``id = "<doc_id>#<id_sec>"``, ``chunk_index`` = section order in the document, ``title`` = the
  section's heading (the document title when empty), ``url`` = ``None``.
- Dialogues: ``user`` -> customer, ``agent`` -> agent. ``intent`` = domain (``ssa``, ``va``,
  ``dmv``, ``studentaid``). ``meta``: ``domain``, ``split`` (original) and ``grounding``, keyed by
  the *index in ``Conversation.turns``* of each agent turn: ``{"da", "refs": [{"doc_id", "id_sp",
  "label"}], "gold_sections": [chunk ids]}``. ``gold_sections`` are the chunks whose section
  contains a referenced span.
- Text is used as published, with whitespace normalised (``clean.normalise_whitespace``); the
  grounded path does not run the voice clean rules (no sign-off or URL stripping).

Licence: card-only Apache-2.0 (ADR-018): the zip carries no licence file.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, RagChunk, Turn, TurnRole
from cx_voice.data.clean import normalise_whitespace
from cx_voice.data.loaders.base import LoaderError, build

SOURCE: Final = "multidoc2dial"
URL = "https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip"
EXPECTED_SHA256 = "f0c034c249663d7b3cb08b19cf2cc2c3d101372485be982621d4711931a1ce00"
INDEX_VERSION = EXPECTED_SHA256[:12]
"""Index version of the local retriever: the data zip's sha256 prefix."""
DOC_MEMBER = "multidoc2dial/multidoc2dial_doc.json"
SPLITS = ("train", "validation")
MEMBERS = (DOC_MEMBER, *(f"multidoc2dial/multidoc2dial_dial_{s}.json" for s in SPLITS))
_ROLES: dict[str, TurnRole] = {"user": "customer", "agent": "agent"}


def cache_dir() -> Path:
    home = os.environ.get("HF_HOME") or str(Path("~/.cache/huggingface").expanduser())
    return Path(home) / "cx-voice" / SOURCE / INDEX_VERSION


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _download_zip(url: str, dest: Path, sha256: str) -> None:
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


def extract_members(zpath: Path, dest: Path, members: tuple[str, ...] = MEMBERS) -> None:
    """Extract only ``members`` to ``dest/<basename>``; the target is built from the basename."""
    try:
        with zipfile.ZipFile(zpath) as z:
            names = set(z.namelist())
            for member in members:
                if member not in names:
                    raise LoaderError(f"{zpath.name} has no member {member}")
                target = dest / Path(member).name  # never a path taken from the archive
                tmp = target.with_suffix(".part")
                with z.open(member) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                tmp.replace(target)
    except zipfile.BadZipFile as e:
        raise LoaderError(f"{zpath.name} is not a valid zip: {e}") from e


def ensure_data(url: str = URL, dest: Path | None = None, sha256: str = EXPECTED_SHA256) -> Path:
    """Directory holding the three JSON files; download and extract on first use only."""
    dest = dest or cache_dir()
    wanted = [dest / Path(m).name for m in MEMBERS]
    if all(p.is_file() for p in wanted):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "multidoc2dial.zip"
    if not zpath.exists() or _sha256(zpath) != sha256:
        _download_zip(url, zpath, sha256)
    extract_members(zpath, dest)
    return dest


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def parse_docs(raw: dict[str, Any]) -> tuple[list[RagChunk], dict[str, dict[str, str]]]:
    """Section chunks (document order) and the span map ``{doc_id: {id_sp: chunk id}}``."""
    chunks: list[RagChunk] = []
    span_chunk: dict[str, dict[str, str]] = {}
    for domain, docs in raw["doc_data"].items():
        for doc_id, doc in docs.items():
            spans = sorted(doc["spans"].values(), key=lambda s: (s["start_sp"], int(s["id_sp"])))
            seen: dict[str, int] = {}
            owner = span_chunk.setdefault(doc_id, {})
            for sp in spans:
                sec = str(sp["id_sec"])
                cid = f"{doc_id}#{sec}"
                owner[str(sp["id_sp"])] = cid
                text = normalise_whitespace(str(sp["text_sec"]))
                if sec in seen or not text:
                    continue
                seen[sec] = len(seen)
                title = normalise_whitespace(str(sp.get("title") or doc.get("title") or ""))
                chunks.append(
                    RagChunk(
                        id=cid,
                        doc_id=doc_id,
                        chunk_index=seen[sec],
                        title=title,
                        content=text,
                        url=None,
                        source_system=SOURCE,
                        knowledge_domain=domain,
                    )
                )
    return chunks, span_chunk


@functools.lru_cache(maxsize=2)
def _parsed_docs(path: str, mtime_ns: int, size: int) -> tuple[list[RagChunk], dict[str, Any]]:
    return parse_docs(_read_json(Path(path)))


def load_docs(data_dir: Path | None = None) -> tuple[list[RagChunk], dict[str, dict[str, str]]]:
    """Retrieval chunks and the span map of every document (downloads on first use).

    The doc file is parsed once per process and file version; treat the result as read-only.
    """
    path = (data_dir or ensure_data()) / Path(DOC_MEMBER).name
    st = path.stat()
    chunks, spans = _parsed_docs(str(path), st.st_mtime_ns, st.st_size)
    return list(chunks), spans


def _grounding(turn: dict[str, Any], span_chunk: dict[str, dict[str, str]]) -> dict[str, Any]:
    refs = [
        {"doc_id": r["doc_id"], "id_sp": str(r["id_sp"]), "label": r.get("label")}
        for r in turn.get("references") or []
    ]
    gold: list[str] = []
    for r in refs:
        cid = span_chunk.get(r["doc_id"], {}).get(r["id_sp"])
        if cid is not None and cid not in gold:
            gold.append(cid)
    return {"da": turn.get("da"), "refs": refs, "gold_sections": gold}


def parse_dialogue(
    dial: dict[str, Any], span_chunk: dict[str, dict[str, str]]
) -> tuple[list[Turn], dict[str, Any]]:
    """Turns (empty ones dropped) and the grounding of each agent turn by its final index."""
    turns: list[Turn] = []
    grounding: dict[str, Any] = {}
    for t in dial["turns"]:
        role = _ROLES.get(t["role"])
        text = normalise_whitespace(str(t.get("utterance") or ""))
        if role is None or not text:
            continue
        if role == "agent":
            grounding[str(len(turns))] = _grounding(t, span_chunk)
        turns.append(Turn(role=role, text=text))
    return turns, grounding


def fetch_rows(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
    """Dialogues of ``train`` and ``validation``, tagged ``domain`` and ``split``."""
    d = ensure_data()
    for split in SPLITS:
        raw = _read_json(d / f"multidoc2dial_dial_{split}.json")
        for domain, dials in raw["dial_data"].items():
            for dial in dials:
                yield {**dial, "domain": domain, "split": split}


def to_conversation(
    row: dict[str, Any], cfg: SourceConfig, span_chunk: dict[str, dict[str, str]]
) -> Conversation | None:
    turns, grounding = parse_dialogue(row, span_chunk)
    return build(
        SOURCE,
        str(row["dial_id"]),
        cfg,
        turns,
        intent=row["domain"],
        meta={
            "domain": row["domain"],
            "split": row["split"],
            "grounding": grounding,
            "data_sha256": EXPECTED_SHA256,
        },
    )


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    _, span_chunk = load_docs()
    for row in fetch_rows(cfg):
        conv = to_conversation(row, cfg, span_chunk)
        if conv is not None:
            yield conv
