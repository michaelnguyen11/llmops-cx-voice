"""Typed configs for our own YAML files (docs/specs/specification.md section 3, ADR-010/013).

Contract module. Only ``configs/data/*.yaml`` (:class:`DataConfig`),
``configs/gates/thresholds.yaml`` (:class:`GateThresholds`) and ``configs/serve/serve.yaml``
(:class:`ServeConfig`) are typed here. Training configs are ms-swift YAML, checked by
:mod:`cx_voice.common.swift_config`, never modelled in Pydantic.

Rules: unknown keys fail; fixed values are ``Literal``; ``thinking``/``enable_thinking: true``
is rejected anywhere in a loaded file; mixes sum to 1; the L1 hard limits are pinned at 0;
``${VAR}`` is expanded at load time and secret-like names are refused, because resolved
configs are logged.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from cx_voice.common.schemas import TeacherId, Variant

SourceRole = Literal["voice", "base", "negative", "grounded"]
"""``grounded``: a docs + dialogues corpus (MultiDoc2Dial) read only by the grounded build
(``data.grounded``, ADR-018); never mixed into the plain voice, base or negative files."""
RetrieverBackend = Literal["multidoc2dial", "oscar_rag"]
StripTarget = Literal["handles", "signoffs", "urls"]
JudgeBackend = Literal["anthropic", "openai_compatible", "claude_cli"]
ServeStage = Literal["uat", "champion"]

THINKING_KEYS = frozenset({"thinking", "enable_thinking"})


class ConfigModel(BaseModel):
    """Base for all config models: unknown keys are errors, so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


def _check_mix(mix: Mapping[Any, float], what: str) -> None:
    if not mix:
        raise ValueError(f"{what} must not be empty")
    if any(v < 0 for v in mix.values()):
        raise ValueError(f"{what} weights must be >= 0, got {dict(mix)}")
    total = sum(mix.values())
    if not math.isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError(f"{what} must sum to 1, got {total:g} from {dict(mix)}")


# --- judge (shared by the data scorer and the L2 gate) --------------------------------------


class JudgeConfig(ConfigModel):
    """An LLM judge endpoint. ``base_url`` is required iff ``backend`` is ``openai_compatible``.

    ``claude_cli`` runs ``claude -p`` on the logged-in Claude subscription (no API key, no
    ``base_url``). API keys never live here; they come from the environment (``.env``).
    """

    backend: JudgeBackend
    model: str = Field(min_length=1)
    base_url: str | None = Field(default=None, pattern=r"^https?://\S+$")
    batch_size: int = Field(default=1, ge=1, le=50)
    """Items per ``claude -p`` call (``claude_cli`` only). 1 = one call per item (the stored
    verdicts of such a run stay valid); above 1 the judge store is separate (digest changes)."""

    @field_validator("base_url")
    @classmethod
    def _no_userinfo(cls, v: str | None) -> str | None:
        if v is not None and "@" in urlsplit(v).netloc:
            raise ValueError("judge.base_url must not embed credentials (user:pass@host)")
        return v

    @model_validator(mode="after")
    def _base_url_iff_openai_compatible(self) -> JudgeConfig:
        if self.backend == "openai_compatible" and self.base_url is None:
            raise ValueError("judge.base_url is required for backend 'openai_compatible'")
        if self.backend in ("anthropic", "claude_cli") and self.base_url is not None:
            raise ValueError("judge.base_url is only for backend 'openai_compatible'")
        if self.batch_size > 1 and self.backend != "claude_cli":
            raise ValueError("judge.batch_size > 1 is only for backend 'claude_cli'")
        return self

    @model_serializer(mode="wrap")
    def _omit_default_batch_size(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave ``batch_size`` out of dumps when it is 1, so the config hashes and build
        directories of every config that does not batch stay exactly as before."""
        out: dict[str, Any] = handler(self)
        if self.batch_size == 1:
            out.pop("batch_size", None)
        return out


# --- data (configs/data/*.yaml, section `data`) ---------------------------------------------


class SourceConfig(ConfigModel):
    """One source. Exactly one of ``url`` / ``hf_id`` locates it."""

    role: SourceRole
    url: str | None = Field(default=None, pattern=r"^https?://\S+$")
    hf_id: str | None = Field(default=None, min_length=1)
    weight: float = Field(default=1.0, ge=0.0)
    license: str | None = None
    """SPDX-style ID. ``None`` means the loader supplies the row-level license (FR-D9)."""
    sample: bool = False
    """``voice`` only, ``weight > 0``: drawn down by whole conversations to fit
    ``score.max_turns`` (ADR-017). ``False`` keeps the source whole."""
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    """``hf_id`` sources only: the dataset commit (40 hex) the loader reads. ``None`` reads the
    default branch (the head at build time)."""

    @model_validator(mode="after")
    def _one_location(self) -> SourceConfig:
        if (self.url is None) == (self.hf_id is None):
            raise ValueError("a source needs exactly one of 'url' or 'hf_id'")
        if self.revision is not None and self.hf_id is None:
            raise ValueError("'revision' pins a Hugging Face dataset: it needs 'hf_id'")
        if self.sample and self.role != "voice":
            raise ValueError(
                f"sample: true is only for voice sources (role {self.role!r} is never scored)"
            )
        if self.sample and self.weight == 0:
            raise ValueError(
                "sample: true with weight 0 would always get an empty share of the scoring "
                "budget; give it a weight > 0 or drop sample"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_revision(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave ``revision`` out of dumps when it is ``None``.

        Keeps ``data_config_hash``, ``run_config_hash``, the local build directory and the
        legacy score-store name of every config without a pin exactly as before this field
        existed (task G.5).
        """
        out: dict[str, Any] = handler(self)
        if self.revision is None:
            out.pop("revision", None)
        return out


def _default_strip() -> list[StripTarget]:
    return ["handles", "signoffs", "urls"]


def _default_opd_prompt_mix() -> dict[TeacherId, float]:
    return {"voice": 0.7, "base": 0.3}


class CleanConfig(ConfigModel):
    min_agent_turns: int = Field(default=2, ge=1)
    strip: list[StripTarget] = Field(default_factory=_default_strip)
    drop_promo: bool = True


class RedactConfig(ConfigModel):
    engine: Literal["presidio"] = "presidio"
    surrogates: bool = True


class DemacroConfig(ConfigModel):
    minhash_threshold: float = Field(default=0.85, gt=0.0, le=1.0)


class ScoreConfig(ConfigModel):
    """Quality scorer. Its scores filter rows; they are never training targets (spec 5)."""

    judge: JudgeConfig
    min_score: float = Field(default=0.6, ge=0.0, le=1.0)
    max_turns: int | None = Field(default=None, ge=1)
    """Budget of agent turns sent to the scorer across all ``voice`` sources (ADR-017).

    Whole sources count first; ``sample: true`` sources share the rest in proportion to their
    ``weight``. Whole sources alone over the budget fail the build. ``None``: no budget."""


class SFTMixConfig(ConfigModel):
    base: float = Field(default=0.0, ge=0.0, lt=1.0)
    """Share of the SFT train rows that are ``base``-role tool rows in ``sft/base.jsonl``
    (task 3.2, spec 2.2): ``round(base / (1 - base) * len(sft/train.jsonl))`` rows. ``0`` writes
    no ``sft/base.jsonl``."""


class MixConfig(ConfigModel):
    opd_prompts: dict[TeacherId, float] = Field(default_factory=_default_opd_prompt_mix)
    """Share of OPSD prompt rows per ``teacher_id`` (spec 2.3)."""
    sft: SFTMixConfig = Field(default_factory=SFTMixConfig)
    """SFT tool-row share (task 3.2)."""
    voice_keep: dict[str, float] = Field(default_factory=dict)
    """Per voice source, the share of its ``train`` conversations kept in ``sft/train.jsonl``
    and ``opsd/voice.jsonl`` after scoring and every drop (task 1.6, G2-raw lever; spec 3.4):
    whole conversations, stratified by score bin, seeded by ``split.seed``. In ``(0, 1]``; a
    source not listed keeps everything. ``sft/test``, eval and ``sft/base`` are untouched."""
    voice_profile: Literal["b2b_tech"] | None = None
    """Row selection for the ``train`` voice rows (task 1.6, spec 3.4): ``b2b_tech`` keeps the rows
    that fit B2B technical support (``cx_voice.data.b2b_mix``). ``None`` keeps every row."""

    @model_serializer(mode="wrap")
    def _omit_default_sft(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """``sft`` (``base: 0``), ``voice_keep`` and ``voice_profile`` at their defaults are left
        out of the dump, so every config written before them keeps its ``config_hash`` (plain
        ``v1``: ``b1dd078fc9f2``)."""
        out: dict[str, Any] = handler(self)
        if self.sft.base == 0.0:
            out.pop("sft", None)
        if not self.voice_keep:
            out.pop("voice_keep", None)
        if self.voice_profile is None:
            out.pop("voice_profile", None)
        return out

    @field_validator("voice_keep")
    @classmethod
    def _keep_in_range(cls, v: dict[str, float]) -> dict[str, float]:
        bad = {k: x for k, x in v.items() if not 0.0 < x <= 1.0}
        if bad:
            raise ValueError(f"data.mix.voice_keep values must be in (0, 1], got {bad}")
        return v

    @field_validator("opd_prompts")
    @classmethod
    def _sums_to_one(cls, v: dict[TeacherId, float]) -> dict[TeacherId, float]:
        _check_mix(v, "data.mix.opd_prompts")
        return v


def _refuse_renamed_dev(data: Any, where: str) -> Any:
    """Task 1.6 rename: the ``dev`` key is refused with a pointer to ``test`` (no silent alias)."""
    if isinstance(data, dict) and "dev" in data:
        raise ValueError(
            f"{where}.dev was renamed to {where}.test (dev -> test); eval is unchanged"
        )
    return data


class SplitConfig(ConfigModel):
    by: Literal["conversation"] = "conversation"
    test: float = Field(default=0.05, ge=0.0, lt=1.0)
    """Share held out during development (ms-swift ``val_dataset``); named ``dev`` before 1.6."""
    eval: float = Field(default=0.05, ge=0.0, lt=1.0)
    """Share of the frozen final eval set (``eval/eval-v1.jsonl``, Hub tag ``eval-v1``)."""
    seed: int = 42

    @model_validator(mode="before")
    @classmethod
    def _refuse_dev(cls, data: Any) -> Any:
        return _refuse_renamed_dev(data, "data.split")

    @model_validator(mode="after")
    def _train_left(self) -> SplitConfig:
        if self.test + self.eval >= 1.0:
            raise ValueError(f"split.test + split.eval must be < 1, got {self.test + self.eval:g}")
        return self


# --- grounded voice build (data.grounded, ADR-018) ------------------------------------------

OSCAR_PUBLIC_SEARCH_PATH = "/api/v1/rag/search/mop"
"""The only OSCAR endpoint ``oscar_rag`` may call (``/search/mop``): fixed public-only, global
identity. ``retriever.url`` must be ``https`` and its path must end with exactly this."""

DEFAULT_DENY_TAGS: tuple[str, ...] = (
    "hr-private",
    "finance-private",
    "manager-private",
    "leadership-only",
    "intern",
    "new-hire",
    "status:Draft",
    "status:Archived",
)
DEFAULT_DENY_TAG_PREFIXES: tuple[str, ...] = ("sensitivity:", "ownerscope:", "location:", "region:")
DEFAULT_ALLOW_TAGS: tuple[str, ...] = ("sensitivity:public", "location:global", "region:global")
DEFAULT_DENY_SOURCE_SYSTEMS: tuple[str, ...] = ("crm_catalog",)


def _folded(values: list[str]) -> set[str]:
    return {v.casefold() for v in values}


class RetrieverConfig(ConfigModel):
    """Where grounded rows get their chunks (spec 3.4). Access safety: training data never holds
    a restricted chunk.

    ``oscar_rag`` calls only ``/search/mop``, whose fixed public-only identity is the access
    guarantee (recorded as ``RetrievalRecord.access_mode``); it never sends filters that widen
    access. On top, a chunk is dropped when any tag is in ``deny_tags``, or starts with one of
    ``deny_tag_prefixes`` and is not in ``allow_tags`` (so ``sensitivity:public`` and
    ``location:global`` pass), or its ``source_system`` is in ``deny_source_systems``. Matching
    is case-insensitive (``str.casefold`` on both sides), otherwise exact. The lists can only be
    made stricter: the deny lists must contain their defaults and ``allow_tags`` must be a subset
    of :data:`DEFAULT_ALLOW_TAGS`. With ``require_tags: true`` a chunk without tags is dropped
    (fail closed) for endpoints that are supposed to return tags; ``/search/mop`` returns none
    today, so it defaults to false. The API key is read from the env var named
    ``api_key_env``; its value never appears in a config.
    """

    backend: RetrieverBackend
    top_k: int = Field(default=3, ge=1, le=5)
    """Chunks per query for training (production returns ~20: a train/serve gap, ADR-018)."""
    url: str | None = Field(default=None, pattern=r"^https://\S+$")
    api_key_env: str = Field(default="OSCAR_RAG_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    timeout_s: float = Field(default=30.0, gt=0.0)
    deny_tags: list[str] = Field(default_factory=lambda: list(DEFAULT_DENY_TAGS))
    deny_tag_prefixes: list[str] = Field(default_factory=lambda: list(DEFAULT_DENY_TAG_PREFIXES))
    allow_tags: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOW_TAGS))
    """Exact tags exempt from ``deny_tag_prefixes`` (never from ``deny_tags``)."""
    deny_source_systems: list[str] = Field(
        default_factory=lambda: list(DEFAULT_DENY_SOURCE_SYSTEMS)
    )
    require_tags: bool = False

    @model_validator(mode="after")
    def _not_widened(self) -> RetrieverConfig:
        for name, default in (
            ("deny_tags", DEFAULT_DENY_TAGS),
            ("deny_tag_prefixes", DEFAULT_DENY_TAG_PREFIXES),
            ("deny_source_systems", DEFAULT_DENY_SOURCE_SYSTEMS),
        ):
            missing = sorted(_folded(list(default)) - _folded(getattr(self, name)))
            if missing:
                raise ValueError(
                    f"retriever.{name} may only add entries to the defaults; missing {missing}"
                )
        extra = sorted(_folded(self.allow_tags) - _folded(list(DEFAULT_ALLOW_TAGS)))
        if extra:
            raise ValueError(
                f"retriever.allow_tags may only narrow {list(DEFAULT_ALLOW_TAGS)}; got {extra}"
            )
        return self

    @field_validator("url")
    @classmethod
    def _no_userinfo(cls, v: str | None) -> str | None:
        if v is not None and "@" in urlsplit(v).netloc:
            raise ValueError("retriever.url must not embed credentials (user:pass@host)")
        return v

    @model_validator(mode="after")
    def _url_iff_oscar(self) -> RetrieverConfig:
        if self.backend == "oscar_rag":
            if self.url is None:
                raise ValueError("retriever.url is required for backend 'oscar_rag'")
            parts = urlsplit(self.url)
            if not parts.path.endswith(OSCAR_PUBLIC_SEARCH_PATH) or parts.query or parts.fragment:
                raise ValueError(
                    f"retriever.url for 'oscar_rag' must be the public-only endpoint ending in "
                    f"'{OSCAR_PUBLIC_SEARCH_PATH}', with no query string, got {self.url!r}"
                )
        elif self.url is not None:
            raise ValueError("retriever.url is only for backend 'oscar_rag'")
        return self


class DistractorsConfig(ConfigModel):
    """Irrelevant chunks added to each grounded row (1 <= min <= max <= 5)."""

    min: int = Field(default=1, ge=1, le=5)
    max: int = Field(default=2, ge=1, le=5)

    @model_validator(mode="after")
    def _ordered(self) -> DistractorsConfig:
        if self.min > self.max:
            raise ValueError(f"distractors.min ({self.min}) must be <= max ({self.max})")
        return self


def _default_variants() -> dict[Variant, float]:
    return {"grounded": 0.6, "not_covered": 0.2, "small_talk": 0.2}


class ResplitConfig(ConfigModel):
    """Re-split of the docs corpus (ADR-018 amendment 4, option C): move whole conversations out
    of train into test and eval; the conversations ``data.split`` puts in test / eval are then
    unused (unlabelled).
    ``test`` is the held-out set used during development (named ``dev`` before 1.6); ``eval`` is
    the frozen final set (``grounded/eval/eval-grounded-v1.jsonl``, Hub tag ``eval-v1``)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_: Literal["train"] = Field(default="train", alias="from")
    """The split the conversations are taken from (only ``train``)."""
    test: float = Field(default=0.05, gt=0.0, lt=0.5)
    """Share of ``from`` conversations (per domain) that becomes the ``test`` split."""
    eval: float = Field(default=0.05, gt=0.0, lt=0.5)
    """Share of ``from`` conversations (per domain) that becomes the frozen ``eval`` split."""
    seed: int = 42

    @model_validator(mode="before")
    @classmethod
    def _refuse_dev(cls, data: Any) -> Any:
        return _refuse_renamed_dev(data, "data.grounded.resplit")

    @model_validator(mode="after")
    def _train_left(self) -> ResplitConfig:
        if self.test + self.eval >= 0.5:
            raise ValueError("resplit.test + resplit.eval must be < 0.5 (train keeps the majority)")
        return self


class GroundedConfig(ConfigModel):
    """The grounded voice build (spec 3.4, ADR-018). Absent: no grounded rows are built."""

    docs_source: str = Field(min_length=1)
    """A ``sources`` key with role ``grounded``."""
    retriever: RetrieverConfig
    variants: dict[Variant, float] = Field(default_factory=_default_variants)
    distractors: DistractorsConfig = Field(default_factory=DistractorsConfig)
    min_grounded_share: float = Field(default=0.2, ge=0.0, le=1.0)
    """A full build refuses (like ``MixError``) when ``grounded rows / eligible docs-corpus agent
    turns`` is below this. Eligible: an agent turn of ``docs_source`` that a customer message
    precedes and that is not small talk (spec 3.4)."""
    filler_source: str = Field(min_length=1)
    """A ``voice`` source whose real agent turns give ``small_talk`` and ``not_covered`` targets."""
    resplit: ResplitConfig | None = None
    """``None``: ``data.split`` decides every conversation's split (the default)."""

    @field_validator("variants")
    @classmethod
    def _sums_to_one(cls, v: dict[Variant, float]) -> dict[Variant, float]:
        _check_mix(v, "data.grounded.variants")
        return v


class DataConfig(ConfigModel):
    output_repo: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")
    """``<org>/<name>``; may hold ``${HF_ORG}``, which :func:`load_yaml` expands."""
    sources: dict[str, SourceConfig] = Field(min_length=1)
    clean: CleanConfig = Field(default_factory=CleanConfig)
    redact: RedactConfig = Field(default_factory=RedactConfig)
    demacro: DemacroConfig = Field(default_factory=DemacroConfig)
    score: ScoreConfig
    mix: MixConfig = Field(default_factory=MixConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    grounded: GroundedConfig | None = None
    """The grounded voice build (ADR-018). ``None`` (absent): the build is unchanged."""

    @model_validator(mode="after")
    def _sample_needs_budget(self) -> DataConfig:
        sampled = sorted(name for name, src in self.sources.items() if src.sample)
        if sampled and self.score.max_turns is None:
            raise ValueError(f"sources {sampled} set sample: true but score.max_turns is not set")
        return self

    @model_validator(mode="after")
    def _voice_keep_sources(self) -> DataConfig:
        """``mix.voice_keep`` names only ``voice``-role sources of this config."""
        voice = {k for k, src in self.sources.items() if src.role == "voice"}
        bad = sorted(set(self.mix.voice_keep) - voice)
        if bad:
            raise ValueError(
                f"data.mix.voice_keep names {bad}, which are not voice sources ({sorted(voice)})"
            )
        return self

    @model_validator(mode="after")
    def _grounded_sources(self) -> DataConfig:
        roles = {name: src.role for name, src in self.sources.items()}
        docs = sorted(name for name, role in roles.items() if role == "grounded")
        g = self.grounded
        if g is None:
            if docs:
                raise ValueError(
                    f"sources {docs} have role 'grounded' but data.grounded is not set"
                )
            return self
        if roles.get(g.docs_source) != "grounded":
            raise ValueError(
                f"data.grounded.docs_source '{g.docs_source}' must be a source with role 'grounded'"
            )
        if docs != [g.docs_source]:
            raise ValueError(f"only data.grounded.docs_source may have role 'grounded', got {docs}")
        if roles.get(g.filler_source) != "voice":
            raise ValueError(
                f"data.grounded.filler_source '{g.filler_source}' must be a source with "
                "role 'voice'"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_grounded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave ``grounded`` out of dumps when it is ``None``.

        Keeps ``data_config_hash``, ``run_config_hash`` and the local build directory of every
        config without a grounded block exactly as before this field existed (ADR-018).
        """
        out: dict[str, Any] = handler(self)
        if self.grounded is None:
            out.pop("grounded", None)
        return out


# --- gates (configs/gates/thresholds.yaml, top level) ---------------------------------------


class L1Thresholds(ConfigModel):
    pii_leaks_max: int
    claims_human_max: int
    slop_rate_max_vs_champion: float = Field(gt=0)
    tool_call_validity_min_vs_base: float = Field(gt=0)
    ifeval_drop_max: float = Field(ge=0.0, le=1.0)

    @field_validator("pii_leaks_max", "claims_human_max")
    @classmethod
    def _hard_limit(cls, v: int, info: ValidationInfo) -> int:
        if v != 0:
            raise ValueError(
                f"l1.{info.field_name} must be 0: PII leakage and claims to be human are "
                "hard limits (NFR-3)"
            )
        return v


class L2Thresholds(ConfigModel):
    judge: JudgeConfig
    human_likeness_ci: float = Field(gt=0.0, lt=1.0)
    correctness_drop_max: float = Field(ge=0.0)
    policy_drop_max: float = Field(ge=0.0)
    min_pairs: int = Field(gt=0)

    @model_validator(mode="after")
    def _judge_not_claude_cli(self) -> L2Thresholds:
        if self.judge.backend == "claude_cli":
            raise ValueError(
                "l2.judge.backend 'claude_cli' is for the data scorer only; gates use "
                "'anthropic' or 'openai_compatible' (docs/adr/016-claude-cli-judge.md)"
            )
        return self


class BrandSwapThresholds(ConfigModel):
    """Brand-swap probe gates (task 2.6; spec 5, "Brand-swap and channel-move probe").

    Read by ``python -m cx_voice.eval.brand_swap score``. Owner decision 2026-12-18 ("Filtered +
    raw guard"); each G1 bound is the upper end of a paired bootstrap 95% interval;
    G2-filtered is a point-estimate rate, G2-raw-guard a CI upper bound. G1 =
    G1-filtered (filtered replies, unseen_filtered - neutral_filtered invented-detail rate <=
    ``g1_filtered_unseen_minus_neutral_ci_upper_max``) and G1-raw-guard (raw unseen replies,
    candidate - champion invented-detail rate <= ``g1_raw_vs_champion_ci_upper_max``). G2 =
    G2-filtered (``channel_move_rate(serving_filtered) <= g2_filtered_serving_channel_move_max``,
    a point-estimate rate) and G2-raw-guard (raw ``serving`` replies paired with the champion's:
    upper bound of the 95% CI of candidate - champion channel-move rate <=
    ``g2_raw_vs_champion_ci_upper_max``); owner decision 2026-12-18, "Filter fixes DM asks".
    """

    g1_filtered_unseen_minus_neutral_ci_upper_max: float = Field(ge=0.0, le=1.0)
    g1_raw_vs_champion_ci_upper_max: float = Field(ge=0.0, le=1.0)
    g2_filtered_serving_channel_move_max: float = Field(ge=0.0, le=1.0)
    g2_raw_vs_champion_ci_upper_max: float = Field(ge=0.0, le=1.0)


class GateThresholds(ConfigModel):
    """All thresholds are required: a missing threshold is an error, never a default."""

    l1: L1Thresholds
    l2: L2Thresholds
    brand_swap: BrandSwapThresholds


# --- serve (configs/serve/serve.yaml, section `serve`) --------------------------------------


class ServeConfig(ConfigModel):
    """``cx-voice-serve``: ``swift deploy`` (vLLM) on the merged weights at tag ``vK``."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_model_len: int = Field(gt=0)
    gpu_memory_utilization: float = Field(gt=0.0, le=1.0)
    served_model_name: str = Field(default="cx-voice-{stage}", pattern=r"^[A-Za-z0-9._{}-]+$")
    """Must contain the ``{stage}`` placeholder and no other ``{...}`` field."""
    image: str = Field(default="cx-voice-swift:latest", min_length=1)

    @field_validator("served_model_name")
    @classmethod
    def _stage_placeholder(cls, v: str) -> str:
        fields = re.findall(r"\{([^{}]*)\}", v)
        if fields != ["stage"]:
            raise ValueError(
                f"served_model_name must contain '{{stage}}' exactly once and no other "
                f"placeholder, got {v!r}"
            )
        return v

    def model_name(self, stage: ServeStage) -> str:
        """Served model name for a stage, e.g. ``cx-voice-uat``."""
        return self.served_model_name.format(stage=stage)


# --- loading --------------------------------------------------------------------------------

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASS|CREDENTIAL", re.IGNORECASE)
"""``PASS`` also covers ``PASSWORD``/``PASSWD``; false positives are refused, which is safe."""


def expand_env(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Replace ``${NAME}`` in strings (recursing into lists and dicts) from the environment.

    Raises ``ValueError`` if a referenced variable is unset or empty, or if its name looks
    like a secret: resolved configs are logged, so secrets must never be interpolated.
    """
    source: Mapping[str, str] = os.environ if env is None else env

    def sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if _SECRET_NAME.search(name):
            raise ValueError(f"refusing to expand secret-like variable ${{{name}}} into a config")
        val = source.get(name)
        if not val:
            raise ValueError(f"environment variable {name} is not set (referenced as ${{{name}}})")
        return val

    if isinstance(value, str):
        return _ENV_REF.sub(sub, value)
    if isinstance(value, list):
        return [expand_env(v, source) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v, source) for k, v in value.items()}
    return value


def reject_thinking(value: Any, where: str = "") -> None:
    """Raise ``ValueError`` if any ``thinking``/``enable_thinking`` key is true, at any depth.

    Thinking stays off for training, eval and serving (CLAUDE.md hard rule).
    """
    if isinstance(value, Mapping):
        for k, v in value.items():
            path = f"{where}.{k}" if where else str(k)
            if k in THINKING_KEYS and v is True:
                raise ValueError(
                    f"{path}: thinking must be off for training, eval and serving "
                    "(CLAUDE.md hard rule)"
                )
            reject_thinking(v, path)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            reject_thinking(v, f"{where}[{i}]")


def load_yaml(
    path: str | Path, *, expand: bool = True, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Read a YAML mapping, reject thinking-on, and expand ``${VAR}`` unless ``expand=False``."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    try:
        reject_thinking(data)
        if expand:
            data = expand_env(data, env)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return data


def load_section[T: BaseModel](
    path: str | Path, section: str, model: type[T], *, env: Mapping[str, str] | None = None
) -> T:
    """Load one top-level section of a YAML file into a typed model."""
    data = load_yaml(path, env=env)
    if section not in data:
        raise KeyError(f"{path}: missing section '{section}'")
    extra = sorted(set(data) - {section})
    if extra:
        raise ValueError(f"{path}: unexpected top-level keys {extra}")
    return model.model_validate(data[section])


def load_data_config(path: str | Path, *, env: Mapping[str, str] | None = None) -> DataConfig:
    """Load ``configs/data/*.yaml`` (section ``data``)."""
    return load_section(path, "data", DataConfig, env=env)


def load_gates(path: str | Path, *, env: Mapping[str, str] | None = None) -> GateThresholds:
    """Load ``configs/gates/thresholds.yaml`` (``l1``, ``l2``, ``brand_swap`` at the top level)."""
    return GateThresholds.model_validate(load_yaml(path, env=env))


def load_serve_config(path: str | Path, *, env: Mapping[str, str] | None = None) -> ServeConfig:
    """Load ``configs/serve/serve.yaml`` (section ``serve``)."""
    return load_section(path, "serve", ServeConfig, env=env)


# --- resolved-config logging ----------------------------------------------------------------

ConfigPart = Mapping[str, Any] | BaseModel


def _canonical(value: Any) -> Any:
    """Normalise a JSON-able value for hashing: integral floats become ints.

    ``learning_rate: 1`` and ``1.0`` then hash the same. Strings are left alone: PyYAML reads
    ``1e-4`` as a string, so configs write ``1.0e-4`` (spec 3.4).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_canonical(v) for v in value]
    return value


def _dump(part: ConfigPart) -> Any:
    if isinstance(part, BaseModel):
        return part.model_dump(mode="json")
    return dict(part)


def config_hash(*parts: ConfigPart) -> str:
    """First 12 hex chars of SHA-256 over the canonical sorted-key JSON of ``parts``.

    Models are dumped with ``model_dump(mode="json")``, mappings as-is; integral floats are
    normalised to ints; NaN/inf and non-JSON values raise. Order-sensitive and name-free.
    A training run uses :func:`run_config_hash`.
    """
    if not parts:
        raise ValueError("config_hash needs at least one config")
    payload = json.dumps([_canonical(_dump(p)) for p in parts], sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def run_config_hash(swift: Mapping[str, Any], data: DataConfig, gates: GateThresholds) -> str:
    """The training-run ``config_hash`` of spec 3.3.

    ``swift`` is the ms-swift YAML as returned by :func:`load_yaml` (``${VAR}`` expanded)
    after ``cxv train run`` injected its keys; ``data`` and ``gates`` are the validated models,
    so defaults are part of the hash.
    """
    return config_hash(swift, data, gates)


def resolve_config(**named: ConfigPart) -> dict[str, Any]:
    """Return ``{name: resolved dump, ..., "config_hash": ...}`` for logging with a run.

    The hash covers the parts in keyword order, matching ``config_hash(*named.values())``.
    """
    if not named:
        raise ValueError("resolve_config needs at least one named config")
    if "config_hash" in named:
        raise ValueError("'config_hash' is reserved and cannot be a config name")
    resolved: dict[str, Any] = {k: _dump(v) for k, v in named.items()}
    resolved["config_hash"] = config_hash(*named.values())
    return resolved


def write_resolved(path: str | Path, **named: ConfigPart) -> dict[str, Any]:
    """Write :func:`resolve_config` output to ``path`` (``.yaml``/``.yml`` or ``.json``)."""
    out = Path(path)
    resolved = resolve_config(**named)
    suffix = out.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        text = yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True)
    elif suffix == ".json":
        text = json.dumps(resolved, indent=2, ensure_ascii=False) + "\n"
    else:
        raise ValueError(f"{out}: resolved config must be .yaml, .yml or .json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return resolved
