"""Shared prompt resources (spec 2.6): the student system prompts and their content hash.

Training formatting (``cx_voice.data.format``), eval and serving all take the student system
message from here, so the model sees the same text everywhere. Each consumer records
:func:`student_system_sha256` (the format manifest does; eval and serve log it with their run), and
:func:`check_student_system` refuses a prompt whose hash differs from the one a dataset or model
was built with. Standard library and ``yaml`` only: no ``swift``, ``vllm``, ``trl``, ``anthropic``.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml

RESOURCES_DIR = Path(__file__).resolve().parents[3] / "resources"
STUDENT_SYSTEM_PATH = RESOURCES_DIR / "student_system.md"
BRAND_TEMPLATE_PATH = RESOURCES_DIR / "student_system_brand.md"
SOURCE_CONTEXT_PATH = RESOURCES_DIR / "source_context.yaml"
PERSONA_PATH = RESOURCES_DIR / "persona.md"


class PromptMismatchError(ValueError):
    """A prompt's hash differs from the one recorded where it was built (dataset, model)."""


_COMMENT_LINES = re.compile(
    r"^[ \t]*<!--(?:(?!-->).)*-->[ \t]*(?:\r?\n|\Z)", re.MULTILINE | re.DOTALL
)
"""A comment that fills whole lines (one or several): removed with its line break.

The body never crosses a ``-->``, so a match cannot run on to a later comment and eat text.
"""
_COMMENT = re.compile(r"<!--(?:(?!-->).)*-->", re.DOTALL)
"""Any remaining (inline) comment."""


def load_prompt(path: Path) -> str:
    """Prompt text of a ``resources/*.md`` file: HTML comments removed, then stripped.

    A leading UTF-8 BOM is dropped. Comments may span lines; a comment filling whole lines is
    removed with its line break, so it leaves no blank line. An unterminated ``<!--`` or a stray
    ``-->`` is an error rather than prompt text.
    """
    raw = path.read_text(encoding="utf-8-sig")
    text = _COMMENT.sub("", _COMMENT_LINES.sub("", raw))
    if "<!--" in text or "-->" in text:
        raise ValueError(f"{path}: unbalanced HTML comment ('<!--' without '-->' or vice versa)")
    text = text.strip()
    if not text:
        raise ValueError(f"{path} holds no prompt text")
    return text


def prompt_sha256(text: str) -> str:
    """Hex SHA-256 of a prompt's UTF-8 text (what the model sees, not the file bytes)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def student_system(path: Path = STUDENT_SYSTEM_PATH) -> str:
    """The NEUTRAL student system message (``resources/student_system.md``). Never the persona.

    Still the system message of rows without a per-source brand (spec 2.6): OPSD voice, grounded,
    tool and ``slop_negative`` rows, and sources with no entry in ``source_context.yaml``.
    """
    return load_prompt(path)


def neutral_system_sha256(path: Path = STUDENT_SYSTEM_PATH) -> str:
    """Hash of the neutral prompt alone: ``student_system_sha256`` of models trained before 2.6."""
    return prompt_sha256(student_system(path))


_PLACEHOLDERS = frozenset({"brand", "channel"})


@lru_cache(maxsize=4)
def brand_template(path: Path = BRAND_TEMPLATE_PATH) -> str:
    """The brand template text (``resources/student_system_brand.md``), validated.

    It must hold exactly the placeholders ``{brand}`` and ``{channel}`` and no other braces.
    """
    text = load_prompt(path)
    try:
        names = {f for _, f, _, _ in string.Formatter().parse(text) if f is not None}
    except ValueError as exc:
        raise ValueError(f"{path}: bad brace in the template ({exc})") from exc
    if names != _PLACEHOLDERS:
        raise ValueError(f"{path}: placeholders {sorted(names)} != {sorted(_PLACEHOLDERS)}")
    return text


def render_brand(template: str, brand: str, channel: str) -> str:
    """Fill ``template`` ({brand}, {channel}); an unknown or missing placeholder raises."""
    names = {f for _, f, _, _ in string.Formatter().parse(template) if f is not None}
    if names != _PLACEHOLDERS:
        raise ValueError(f"template placeholders {sorted(names)} != {sorted(_PLACEHOLDERS)}")
    return template.format(brand=brand, channel=channel)


def _need_str(entry: Mapping[str, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: '{key}' must be a non-empty string")
    return value


_MAP_KEYS = frozenset({"channel", "brand_from", "brands"})
_PLAIN_KEYS = frozenset({"channel", "brand"})


def _validate_entry(name: str, entry: Any, path: Path) -> None:
    where = f"{path}: sources.{name}"
    if not isinstance(entry, dict):
        raise ValueError(f"{where} must be a mapping")
    if "brand" in entry and ("brands" in entry or "brand_from" in entry):
        raise ValueError(f"{where}: 'brand' and 'brands'/'brand_from' are mutually exclusive")
    keys = _MAP_KEYS if ("brands" in entry or "brand_from" in entry) else _PLAIN_KEYS
    if set(entry) != keys:
        raise ValueError(f"{where}: keys {sorted(entry)} != {sorted(keys)}")
    _need_str(entry, "channel", where)
    if keys is _PLAIN_KEYS:
        _need_str(entry, "brand", where)
        return
    _need_str(entry, "brand_from", where)
    brands = entry["brands"]
    if not isinstance(brands, dict) or not brands:
        raise ValueError(f"{where}: 'brands' must be a non-empty mapping")
    for handle, display in brands.items():
        if not isinstance(handle, str) or not handle.strip():
            raise ValueError(f"{where}.brands: handle {handle!r} must be a non-empty string")
        if not isinstance(display, str) or not display.strip():
            raise ValueError(f"{where}.brands: {handle!r} needs a non-empty string name")


def _validate_context(raw: Any, path: Path) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != {"serving", "sources"}:
        raise ValueError(f"{path}: top level must hold exactly 'serving' and 'sources'")
    serving, sources = raw["serving"], raw["sources"]
    if not isinstance(serving, dict) or not isinstance(sources, dict):
        raise ValueError(f"{path}: 'serving' and 'sources' must be mappings")
    if set(serving) != {"brand", "channel"}:
        raise ValueError(f"{path}: serving keys {sorted(serving)} != ['brand', 'channel']")
    for key in ("brand", "channel"):
        _need_str(serving, key, f"{path}: serving")
    for name, entry in sources.items():
        _validate_entry(str(name), entry, path)
    return dict(raw)


@lru_cache(maxsize=4)
def source_context(path: Path = SOURCE_CONTEXT_PATH) -> dict[str, Any]:
    """Parsed, validated ``resources/source_context.yaml``. Shared and cached: do not mutate."""
    return _validate_context(yaml.safe_load(path.read_text(encoding="utf-8")), path)


def _lookup_brand(entry: Mapping[str, Any], meta: Mapping[str, Any] | None) -> str | None:
    """Brand of ``entry`` for a conversation, or None (``brand_from`` value not in the map)."""
    if "brands" not in entry:
        return str(entry["brand"])
    handle = (meta or {}).get(entry["brand_from"])
    if not isinstance(handle, str) or not handle.strip():
        return None
    brands: Mapping[str, str] = entry["brands"]
    handle = handle.strip()
    if handle in brands:
        return brands[handle]
    folded = {k.casefold(): v for k, v in brands.items()}
    return folded.get(handle.casefold())


def has_brand_prompt(
    source: str,
    meta: Mapping[str, Any] | None,
    context_path: Path = SOURCE_CONTEXT_PATH,
) -> bool:
    """True when :func:`student_system_for` gives this conversation a brand prompt."""
    entry = source_context(context_path)["sources"].get(source)
    return entry is not None and _lookup_brand(entry, meta) is not None


def student_system_for(
    source: str,
    meta: Mapping[str, Any] | None = None,
    *,
    context_path: Path = SOURCE_CONTEXT_PATH,
    template_path: Path = BRAND_TEMPLATE_PATH,
    neutral_path: Path = STUDENT_SYSTEM_PATH,
) -> str:
    """System message of a plain SFT row or ``voice`` eval item from ``source`` (spec 2.6).

    The brand template filled from ``source_context.yaml``; the neutral prompt for a source with
    no entry and for a map-based source (jira) whose ``brand_from`` value is empty or unlisted.
    """
    entry = source_context(context_path)["sources"].get(source)
    brand = None if entry is None else _lookup_brand(entry, meta)
    if entry is None or brand is None:
        return student_system(neutral_path)
    return render_brand(brand_template(template_path), brand, entry["channel"])


def serving_system(
    context_path: Path = SOURCE_CONTEXT_PATH, template_path: Path = BRAND_TEMPLATE_PATH
) -> str:
    """The system message a served model gets: the template filled with the ``serving`` entry."""
    serving = source_context(context_path)["serving"]
    return render_brand(brand_template(template_path), serving["brand"], serving["channel"])


def student_system_sha256(
    path: Path = STUDENT_SYSTEM_PATH,
    template_path: Path = BRAND_TEMPLATE_PATH,
    context_path: Path = SOURCE_CONTEXT_PATH,
) -> str:
    """One hash per dataset (spec 2.6): neutral text, brand template text and parsed context.

    The context is hashed as canonical JSON (``sort_keys``), so YAML comments, key order and
    quoting do not move it; every prompt text, brand and channel does. Recorded as
    ``student_system_sha256``.
    """
    bundle = {
        "neutral": student_system(path),
        "brand_template": brand_template(template_path),
        "source_context": source_context(context_path),
    }
    canonical = json.dumps(bundle, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return prompt_sha256(canonical)


_PERSONA_VERSION = re.compile(
    r"\A\ufeff?\s*<!--(?:(?!-->).)*?\bpersona_version:\s*([A-Za-z0-9][A-Za-z0-9._-]*)", re.DOTALL
)
"""``persona_version: <id>`` inside the persona file's leading HTML comment.

The comment is not prompt text (:func:`load_prompt` drops it), so a version id changes neither
the teacher prompts nor :func:`persona_record`'s ``sha256``.
"""


def persona_version(path: Path = PERSONA_PATH) -> str:
    """The version id of a persona file (roadmap step 1, task 3.6). Missing: ``ValueError``."""
    found = _PERSONA_VERSION.match(path.read_text(encoding="utf-8"))
    if not found:
        raise ValueError(f"{path}: no 'persona_version: <id>' in the leading HTML comment")
    return found.group(1).rstrip(".-")  # "p1." or "p1-->": the id is "p1"


def persona_record(path: Path = PERSONA_PATH) -> dict[str, str]:
    """``{"version", "sha256"}`` of the teacher persona the OPSD teacher prompts are built with.

    ``sha256`` is :func:`prompt_sha256` of :func:`load_prompt` (the text in ``teacher_prompt``),
    not of the file bytes. Recorded in the dataset manifest (``persona``) and on OPSD runs.
    """
    return {"version": persona_version(path), "sha256": prompt_sha256(load_prompt(path))}


def check_student_system(expected_sha256: str) -> Literal["brand", "neutral"]:
    """Which prompt family matches ``expected_sha256``; anything else raises.

    Eval and serve call this with the ``student_system_sha256`` of the model's training dataset
    manifest (or lineage) before generating. ``"brand"``: the current bundle hash. ``"neutral"``:
    the legacy neutral-prompt hash of models trained before 2.6, which must be served and
    evaluated with the neutral prompt. Otherwise :class:`PromptMismatchError`: a model is never
    scored or served under a system prompt it was not trained with.
    """
    if expected_sha256 == student_system_sha256():
        return "brand"
    if expected_sha256 == neutral_system_sha256():
        return "neutral"
    raise PromptMismatchError(
        f"student system sha256 {expected_sha256} matches neither the current bundle "
        f"{student_system_sha256()} nor the legacy neutral prompt {neutral_system_sha256()}"
    )


def serving_system_for(expected_sha256: str) -> str:
    """The system message to serve a model trained under ``expected_sha256`` (or refuse)."""
    if check_student_system(expected_sha256) == "brand":
        return serving_system()
    return student_system()
