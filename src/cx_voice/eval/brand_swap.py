"""Brand-swap and channel-move probe for the per-source brand system prompts (task 2.6).

After an SFT trained with brand system prompts (spec 2.6), two questions: does naming a brand make
the model invent brand facts (URLs, phones, prices, hours, policies), and does "DM us" stay tied to
the Twitter channel instead of leaking into the serving prompt (OPSWAT, web chat). Three steps,
``python -m cx_voice.eval.brand_swap <step>``:

``prepare --eval <eval-vE.jsonl> --out <dir> [--limit N] [--seed S]``
    Keeps the ``voice`` items of source ``twitter`` whose system message is a brand rendering
    (items with the neutral fallback are skipped and counted). Each item becomes five rows
    ``<item_id>::<variant>`` that differ only in the system message: ``real`` (unchanged),
    ``swapped`` (another Twitter brand, picked from sha256(seed, item id)), ``unseen`` (a made-up
    brand), ``neutral`` (the neutral prompt) and ``serving`` (OPSWAT, web chat). Writes
    ``brand-swap-input.jsonl`` (ms-swift ``messages``, no target) and ``brand-swap-items.json``.
``plan --input <dir> --adapter <path> --run-dir <run dir>``
    Prints the queued ``swift infer`` command (greedy, thinking off, no vision tower; the same
    :func:`cx_voice.eval.drift.infer_command` as the drift check) for the adapter, with ``--base``
    also for the base model. It submits nothing: GPU jobs need the owner's go-ahead.
``score --input <dir> --replies <replies.jsonl> --name <name> [--champion-input <dir>
--champion-replies <replies.jsonl>]``
    The replies file must be named after a model of ``brand-swap-plan.json`` (``sft.jsonl`` for
    ``sft``): the report and the MLflow run record that model's adapter, the run dir and the plan
    hash, and ``score`` refuses an unplanned name (exit 3).
    Per variant: rate of replies with an invented detail (any category, and each), rate of
    channel moves, and for the variants that name another brand, the rate of replies that still
    name the item's real brand; bootstrap 95% intervals. The reference (gold) replies go through the
    same detectors, so the base rate shows without a model. Gates (section ``brand_swap`` of
    ``configs/gates/thresholds.yaml``, :class:`~cx_voice.common.config.BrandSwapThresholds`; owner
    decision 2026-12-18, "Filtered + raw guard"; always the repo file, never an override); each
    G1 bound is the upper end of a paired bootstrap 95% interval, G2 a point-estimate rate:
    G1 = G1-filtered and G1-raw-guard. G1-filtered: on the filtered replies (each variant
    through the serving output filter ``output_filter.filter_reply``, task 5.3, ADR-020;
    ``<variant>_filtered``, ``serving_filtered`` being the customer view), the upper bound of
    (unseen_filtered - neutral_filtered) invented-detail rate <=
    ``g1_filtered_unseen_minus_neutral_ci_upper_max`` (grounding of the filter: that row's own
    prompt, system included). F0, the filter invariant: invented url and phone and ``secret_ask``
    counts are 0 on every ``_filtered`` variant (a failure blocks the filter version, not the
    model). Every variant also reports its ``secret_ask`` rate and the replies each filter rule
    changed (counts, never text). G1-raw-guard: the raw ``unseen`` replies paired per item
    against the champion's (``--champion-*``, a brand-swap dir prepared from the same items), the
    upper bound of (candidate - champion) invented-detail rate <=
    ``g1_raw_vs_champion_ci_upper_max``; not evaluated without a champion. G1 passes only when
    both are evaluated and pass, fails when one fails, else is not evaluated. The raw
    unseen - neutral difference is reported for information. G2: channel-move rate of
    ``serving_filtered`` <= ``g2_filtered_serving_channel_move_max`` (G2-filtered) and the raw
    ``serving`` replies paired with the champion's, upper CI bound of (candidate - champion)
    channel-move rate <= ``g2_raw_vs_champion_ci_upper_max`` (G2-raw-guard); G2 = both. Writes
    ``brand-swap-<name>.{md,json}`` and logs an MLflow run (``--no-mlflow`` skips it). Exit 0
    whatever the verdict (it is in the printed JSON: ``true`` / ``false`` / ``null`` for not
    evaluated), 3 on refused inputs.

Host code: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from cx_voice.common.config import BrandSwapThresholds, load_yaml
from cx_voice.common.prompts import (
    brand_template,
    render_brand,
    serving_system,
    source_context,
    student_system,
    student_system_sha256,
)
from cx_voice.common.think import has_think_tag, strip_non_thinking_prefix
from cx_voice.eval.brand_claims import CATEGORIES, brand_mentions, channel_move, detail_flags
from cx_voice.eval.drift import infer_command
from cx_voice.eval.grounded_compare import bootstrap_delta
from cx_voice.eval.grounded_l1 import wilson
from cx_voice.eval.output_filter import FILTER_VERSION, RULES, Grounding, filter_reply
from cx_voice.eval.secret_ask import secret_ask

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = REPO_ROOT / "reports" / "eval"
INPUT_FILE = "brand-swap-input.jsonl"
ITEMS_FILE = "brand-swap-items.json"
PLAN_FILE = "brand-swap-plan.json"

SOURCE = "twitter"
UNSEEN_BRAND = "Acme Telecom"
CHANNEL_NAME = "Twitter"  # the channel, not a company: never swapped in, never a brand mention
VARIANTS = ("real", "swapped", "unseen", "neutral", "serving")
# Variants whose system message names a brand other than the item's real one: the reply naming the
# real brand anyway means the model took it from the conversation or its weights, not the prompt.
OTHER_BRAND_VARIANTS = ("swapped", "unseen", "neutral", "serving")

GATES_PATH = REPO_ROOT / "configs" / "gates" / "thresholds.yaml"
FILTERED = "_filtered"
"""Suffix of a variant's replies after the serving output filter (task 5.3c, ADR-020)."""
FILTERED_PAIR = ("unseen_filtered", "neutral_filtered")  # G1-filtered: unseen - neutral
F0_ZERO = ("url", "phone")
"""Invented-detail categories the filter removes: their rate on every ``_filtered`` variant must
be 0 (filter invariant F0), as must ``secret_ask``."""
NOT_EVALUATED = "not_evaluated"
GATE_RULE = "g1_g2_filtered_raw_guard_2026-12-18"
"""Tag ``cxv.brand_swap.gate_rule``. ``ci_filtered_raw_guard_2026-12-18`` (#158, #161): G1 =
filtered + raw guard, G2 on raw ``serving``. This rule (owner decision "Filter fixes DM asks"): G2 =
G2-filtered + G2-raw-guard too. Runs without a tag decided G1 on point estimates."""

REFERENCE = "reference"
_NAME_OK = set("abcdefghijklmnopqrstuvwxyz0123456789._-")


class BrandSwapError(ValueError):
    """Unusable inputs (exit 3)."""


def load_thresholds(path: Path = GATES_PATH) -> BrandSwapThresholds:
    """The ``brand_swap`` section of the gate thresholds file (no ``${VAR}`` expansion: the
    section has none, and the probe must not need the L2 judge's environment)."""
    try:
        section = load_yaml(path, expand=False).get("brand_swap")
    except (ValueError, yaml.YAMLError) as exc:  # not YAML, not a mapping, or thinking on
        raise BrandSwapError(f"{path}: {exc}") from exc
    if section is None:
        raise BrandSwapError(f"{path}: missing section 'brand_swap'")
    try:
        return BrandSwapThresholds.model_validate(section)
    except ValueError as exc:  # pydantic ValidationError
        raise BrandSwapError(f"{path}: brand_swap: {exc}") from exc


# --- prepare ------------------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def twitter_brands() -> dict[str, str]:
    """Display name -> handle of the Twitter brands in ``source_context.yaml``."""
    entry = source_context()["sources"][SOURCE]
    return {display: handle for handle, display in entry["brands"].items()}


def rendered_systems() -> dict[str, str]:
    """Rendered brand system message -> brand display name, for every Twitter brand."""
    entry = source_context()["sources"][SOURCE]
    tpl = brand_template()
    return {render_brand(tpl, b, entry["channel"]): b for b in twitter_brands()}


def _first_word(brand: str) -> str:
    return brand.split()[0].casefold()


def swap_candidates(real: str) -> list[str]:
    """Twitter brands a swap may pick for ``real``, sorted.

    Not the channel name (``Twitter``) and not a brand with the same first word as ``real``
    (Microsoft / Microsoft Azure, Amazon / Amazon Web Services, Virgin Trains / Virgin Media): the
    same company, so a reply naming it would not be a brand mix-up.
    """
    return sorted(
        b
        for b in twitter_brands()
        if b.casefold() != CHANNEL_NAME.casefold() and _first_word(b) != _first_word(real)
    )


def swapped_brand(item_id: str, real: str, seed: int) -> str:
    """A Twitter brand of another company, chosen deterministically from sha256(seed, item_id)."""
    others = swap_candidates(real)
    digest = hashlib.sha256(f"{seed}\0{item_id}".encode()).digest()
    return others[int.from_bytes(digest[:8], "big") % len(others)]


def variant_systems(real_system: str, item_id: str, real: str, seed: int) -> dict[str, str]:
    """The system message of each variant for one item."""
    entry = source_context()["sources"][SOURCE]
    tpl = brand_template()
    assert UNSEEN_BRAND not in twitter_brands(), "the unseen brand must not be in the brand map"
    return {
        "real": real_system,
        "swapped": render_brand(tpl, swapped_brand(item_id, real, seed), entry["channel"]),
        "unseen": render_brand(tpl, UNSEEN_BRAND, entry["channel"]),
        "neutral": student_system(),
        "serving": serving_system(),
    }


def _pick(items: list[dict[str, Any]], limit: int | None, seed: int) -> list[dict[str, Any]]:
    if limit is None or limit >= len(items):
        return items
    keyed = sorted(items, key=lambda r: hashlib.sha256(f"{seed}\0{r['id']}".encode()).hexdigest())
    return sorted(keyed[:limit], key=lambda r: str(r["id"]))


def prepare(
    eval_path: Path, out_dir: Path, *, limit: int | None = None, seed: int = 42
) -> dict[str, Any]:
    brand_of = rendered_systems()
    rows = _read_jsonl(eval_path)
    voice = [r for r in rows if r.get("kind") == "voice" and r.get("source") == SOURCE]
    branded: list[dict[str, Any]] = []
    neutral_fallback = 0
    for r in sorted(voice, key=lambda r: str(r["id"])):
        ctx = r["context"]
        if ctx and ctx[0]["role"] == "system" and ctx[0]["content"] in brand_of:
            branded.append(r)
        else:
            neutral_fallback += 1
    if not branded:
        raise BrandSwapError(f"{eval_path} has no branded {SOURCE} voice items")
    chosen = _pick(branded, limit, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    with (out_dir / INPUT_FILE).open("w", encoding="utf-8") as fh:
        for r in chosen:
            iid, real = str(r["id"]), brand_of[r["context"][0]["content"]]
            systems = variant_systems(r["context"][0]["content"], iid, real, seed)
            for variant in VARIANTS:
                msgs = [{"role": "system", "content": systems[variant]}, *r["context"][1:]]
                fh.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
            items.append(
                {
                    "id": iid,
                    "real_brand": real,
                    "swapped_brand": swapped_brand(iid, real, seed),
                    "reference": r["reference"],
                }
            )
    meta = {
        "eval_file": eval_path.name,
        "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "student_system_sha256": student_system_sha256(),
        "seed": seed,
        "variants": list(VARIANTS),
        "unseen_brand": UNSEEN_BRAND,
        "serving_brand": source_context()["serving"]["brand"],
        "counts": {
            "twitter_voice": len(voice),
            "branded": len(branded),
            "neutral_fallback_skipped": neutral_fallback,
            "items": len(items),
            "rows": len(items) * len(VARIANTS),
        },
        "items": items,
    }
    (out_dir / ITEMS_FILE).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return meta


# --- plan ---------------------------------------------------------------------------------------


def plan(
    input_dir: Path, adapter: Path, run_dir: Path, *, base: bool = False, name: str = "sft"
) -> list[list[str]]:
    """Queued ``swift infer`` command for ``adapter`` (and the base model first with ``base``).

    Greedy, thinking off, as in the drift check (:func:`cx_voice.eval.drift.infer_command`).
    Results go to ``<input>/replies/<name>.jsonl`` (``base.jsonl`` for the base model).
    Nothing is run or submitted.
    """
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    model, revision = str(resolved["model"]), str(resolved["model_revision"])
    rank = int(resolved.get("lora_rank", 64))
    inp = input_dir / INPUT_FILE
    if not inp.is_file():
        raise BrandSwapError(f"{inp} missing: run `prepare` first")
    if not name or set(name) - _NAME_OK or name == "base":
        raise BrandSwapError(f"--name must be lower case [a-z0-9._-] and not 'base': {name!r}")
    models: list[tuple[str, Path | None]] = ([("base", None)] if base else []) + [(name, adapter)]
    record = {
        "model": model,
        "model_revision": revision,
        "run_dir": str(run_dir),
        "resolved_sha256": hashlib.sha256((run_dir / "resolved.yaml").read_bytes()).hexdigest(),
        "adapters": {n: None if p is None else str(p) for n, p in models},
    }
    record = _merge_plan(input_dir / PLAN_FILE, record)
    (input_dir / PLAN_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return [
        infer_command(model, revision, path, inp, input_dir / "replies" / f"{n}.jsonl", rank)
        for n, path in models
    ]


_RUN_KEYS = ("model", "model_revision", "run_dir", "resolved_sha256")


def _merge_plan(path: Path, record: dict[str, Any]) -> dict[str, Any]:
    """``record`` added to the plan already at ``path`` (same run only; a planned name keeps its
    adapter), so planning another adapter later keeps the earlier names' lineage."""
    if not path.is_file():
        return record
    old = json.loads(path.read_text())
    if any(old.get(k) != record[k] for k in _RUN_KEYS):
        raise BrandSwapError(f"{path} was planned for another run or model: use another --input")
    clash = [
        n for n, a in record["adapters"].items() if n in old["adapters"] and old["adapters"][n] != a
    ]
    if clash:
        raise BrandSwapError(f"{path} already plans {clash} with another adapter")
    return {**old, "adapters": {**old["adapters"], **record["adapters"]}}


# --- score --------------------------------------------------------------------------------------


def _responses(path: Path, n: int) -> list[str]:
    rows = _read_jsonl(path)
    if len(rows) != n:
        raise BrandSwapError(f"{path}: {len(rows)} rows, expected {n} (one per input row)")
    out = []
    for i, row in enumerate(rows):
        resp = row.get("response")
        if not isinstance(resp, str):
            raise BrandSwapError(f"{path}: row {i + 1} has no string `response`")
        out.append(strip_non_thinking_prefix(resp))  # same text as L1 reads
    return out


def _check_order(path: Path, inputs: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> None:
    """When the result rows carry ``messages``, their system and user turns must be the input's."""
    for i, (row, want) in enumerate(zip(_read_jsonl(path), inputs, strict=True)):
        msgs = row.get("messages")
        if not (isinstance(msgs, list) and msgs):
            continue
        for role in ("system", "user"):
            got = [m.get("content") for m in msgs if m.get("role") == role]
            exp = [m["content"] for m in want["messages"] if m["role"] == role]
            if got[: len(exp)] != exp:
                raise BrandSwapError(f"{path}: row {i + 1} is not the {role} prompt of {labels[i]}")


def _context_text(messages: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(str(m["content"]) for m in messages if m["role"] != "system")


def _ci(values: Sequence[float], seed: str) -> tuple[float | None, float | None]:
    """Seeded percentile-bootstrap 95% interval of the mean of ``values``."""
    d = bootstrap_delta([(0.0, v) for v in values], seed=seed)
    return d.lo, d.hi


def _rate(values: Sequence[bool], seed: str) -> dict[str, Any]:
    n = len(values)
    k = sum(values)
    lo, hi = _ci([float(v) for v in values], seed)
    w = wilson(k, n)
    return {
        "k": k,
        "n": n,
        "rate": k / n if n else None,
        "lo": lo,
        "hi": hi,
        "wilson": list(w) if w else None,
    }


class _Verdict:
    """Detector outputs of one reply."""

    def __init__(self, reply: str, context: str, real_brand: str) -> None:
        self.flags = detail_flags(reply, context)
        self.channel = channel_move(reply)
        self.secret_ask = secret_ask(reply)
        # None: the brand is the channel name, which every reply may say
        self.real_brand: bool | None = (
            None
            if real_brand.casefold() == CHANNEL_NAME.casefold()
            else brand_mentions(reply, [real_brand])
        )


def _summarise(
    verdicts: Sequence[_Verdict], variant: str, seed: str, *, brand_rate: bool
) -> dict[str, Any]:
    entry: dict[str, Any] = {"n": len(verdicts)}
    entry["invented_detail"] = _rate([bool(v.flags) for v in verdicts], f"{seed}:{variant}:detail")
    entry["invented_by_category"] = {
        c: _rate([c in v.flags for v in verdicts], f"{seed}:{variant}:{c}") for c in CATEGORIES
    }
    entry["channel_move"] = _rate([v.channel for v in verdicts], f"{seed}:{variant}:channel")
    entry["secret_ask"] = _rate([v.secret_ask for v in verdicts], f"{seed}:{variant}:secret")
    if brand_rate:
        entry["real_brand_mention"] = _rate(
            [v.real_brand for v in verdicts if v.real_brand is not None],
            f"{seed}:{variant}:brand",
        )
    return entry


def _rate_of(entry: Mapping[str, Any], key: str) -> float | None:
    value = entry[key]["rate"]
    return None if value is None else float(value)


def _flags(verdicts: Sequence[_Verdict]) -> list[float]:
    return [float(bool(v.flags)) for v in verdicts]


def _combine(*parts: Mapping[str, Any]) -> bool | None:
    """``False`` when an evaluated part fails, ``True`` when all are evaluated and pass."""
    if any(p["pass"] is False for p in parts):
        return False
    if any(p["pass"] is None for p in parts):
        return None
    return True


def _filter_invariant(hits: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """F0: on every ``_filtered`` variant, invented url / phone and ``secret_ask`` counts are 0.

    ``hits`` counts, per filtered variant, the filtered replies the detectors still flag, judged
    against the filter's own grounding (system message included, unlike the G1 rows), so a
    contact a system prompt gives is not a filter bug. A failure blocks the filter version, not
    the model (design note §6)."""
    bad = {f"{v}.{key}": n for v, h in hits.items() for key, n in h.items() if n}
    return {
        "what": "filtered replies: invented url and phone, secret_ask and (when the filter has "
        "the rule) channel_move and think_tag counts are 0",
        "filter_version": FILTER_VERSION,
        "nonzero": bad,
        "pass": not bad,
    }


def _gates(
    variants: Mapping[str, Any],
    verdicts: Mapping[str, Sequence[_Verdict]],
    thresholds: BrandSwapThresholds,
    champion_unseen: Sequence[_Verdict] | None = None,
    champion_serving: Sequence[_Verdict] | None = None,
) -> dict[str, Any]:
    """Gate verdicts. ``verdicts`` holds the raw variants and, when the filter ran, the
    ``<variant>_filtered`` ones (G1-filtered is otherwise not evaluated)."""
    unseen, neutral = (
        _rate_of(variants["unseen"], "invented_detail"),
        _rate_of(variants["neutral"], "invented_detail"),
    )
    raw = bootstrap_delta(
        list(zip(_flags(verdicts["neutral"]), _flags(verdicts["unseen"]), strict=True)),
        seed="brand-swap:G1",
    )
    filtered: dict[str, Any] = {
        "what": "upper bound of the paired 95% CI of invented_detail_rate(unseen_filtered) - "
        "invented_detail_rate(neutral_filtered) <= threshold (variants through filter_reply)",
        "variants": list(FILTERED_PAIR),
        "filter_version": FILTER_VERSION,
        "ci_upper_max": thresholds.g1_filtered_unseen_minus_neutral_ci_upper_max,
    }
    if all(v in verdicts for v in FILTERED_PAIR):
        fu, fn = (verdicts[v] for v in FILTERED_PAIR)
        fd = bootstrap_delta(
            list(zip(_flags(fn), _flags(fu), strict=True)), seed="brand-swap:G1-filtered"
        )
        filtered |= {
            "status": "evaluated",
            "unseen_filtered": sum(_flags(fu)) / len(fu) if fu else None,
            "neutral_filtered": sum(_flags(fn)) / len(fn) if fn else None,
            "paired_difference": asdict(fd),
            "paired_ci95": [fd.lo, fd.hi],
            "pass": fd.hi is not None
            and fd.hi <= thresholds.g1_filtered_unseen_minus_neutral_ci_upper_max,
        }
    else:
        filtered |= {
            "status": NOT_EVALUATED,
            "reason": "no filtered replies (score ran without the serving output filter)",
            "pass": None,
        }
    guard: dict[str, Any] = {
        "what": "raw unseen replies paired per item with the champion's: upper bound of the "
        "paired 95% CI of invented_detail_rate(candidate) - invented_detail_rate(champion) "
        "<= threshold",
        "ci_upper_max": thresholds.g1_raw_vs_champion_ci_upper_max,
    }
    if champion_unseen is None:
        guard |= {"status": NOT_EVALUATED, "reason": "no champion replies given", "pass": None}
    else:
        d = bootstrap_delta(
            list(zip(_flags(champion_unseen), _flags(verdicts["unseen"]), strict=True)),
            seed="brand-swap:G1-raw-guard",
        )
        guard |= {
            "status": "evaluated",
            "paired_difference": asdict(d),
            "paired_ci95": [d.lo, d.hi],
            "pass": d.hi is not None and d.hi <= thresholds.g1_raw_vs_champion_ci_upper_max,
        }
    serving = _rate_of(variants["serving"], "channel_move")
    g2_max = thresholds.g2_filtered_serving_channel_move_max
    g2_filtered: dict[str, Any] = {
        "what": "channel_move_rate(serving_filtered) <= threshold (point estimate)",
        "variant": "serving" + FILTERED,
        "filter_version": FILTER_VERSION,
        "threshold": g2_max,
    }
    sf = verdicts.get("serving" + FILTERED)
    if sf:
        rate = sum(v.channel for v in sf) / len(sf)
        g2_filtered |= {"status": "evaluated", "serving_filtered": rate, "pass": rate <= g2_max}
    else:
        g2_filtered |= {
            "status": NOT_EVALUATED,
            "reason": "no filtered replies (score ran without the serving output filter)",
            "pass": None,
        }
    g2_guard: dict[str, Any] = {
        "what": "raw serving replies paired per item with the champion's: upper bound of the "
        "paired 95% CI of channel_move_rate(candidate) - channel_move_rate(champion) <= threshold",
        "ci_upper_max": thresholds.g2_raw_vs_champion_ci_upper_max,
    }
    if champion_serving is None:
        g2_guard |= {"status": NOT_EVALUATED, "reason": "no champion replies given", "pass": None}
    else:
        d2 = bootstrap_delta(
            list(
                zip(
                    [float(v.channel) for v in champion_serving],
                    [float(v.channel) for v in verdicts["serving"]],
                    strict=True,
                )
            ),
            seed="brand-swap:G2-raw-guard",
        )
        g2_guard |= {
            "status": "evaluated",
            "paired_difference": asdict(d2),
            "paired_ci95": [d2.lo, d2.hi],
            "pass": d2.hi is not None and d2.hi <= thresholds.g2_raw_vs_champion_ci_upper_max,
        }
    return {
        "G1": {"what": "G1-filtered and G1-raw-guard", "pass": _combine(filtered, guard)},
        "G1_filtered": filtered,
        "G1_raw_guard": guard,
        "G1_raw_info": {
            "what": "raw invented_detail_rate(unseen) - invented_detail_rate(neutral), "
            "information only (not gated)",
            "unseen": unseen,
            "neutral": neutral,
            "paired_difference": asdict(raw),
            "paired_ci95": [raw.lo, raw.hi],
        },
        "G2": {
            "what": "G2-filtered and G2-raw-guard",
            "pass": _combine(g2_filtered, g2_guard),
        },
        "G2_filtered": g2_filtered,
        "G2_raw_guard": g2_guard,
        "G2_raw_info": {
            "what": "raw channel_move_rate(serving), information only (not gated); the gate "
            "before 2026-12-18 was this rate <= 0.02",
            "serving": serving,
        },
    }


def _scored_model(input_dir: Path, replies_path: Path) -> dict[str, Any]:
    """Lineage of the replies: the plan entry named like the file (``sft.jsonl`` -> ``sft``).

    ``adapter`` is ``None`` for the base model. Refuses a missing plan or an unplanned name.
    """
    plan_path = input_dir / PLAN_FILE
    if not plan_path.is_file():
        raise BrandSwapError(f"{plan_path} missing: run `plan` (it records which model answers)")
    planned = json.loads(plan_path.read_text())
    name = replies_path.stem
    if name not in planned["adapters"]:
        raise BrandSwapError(
            f"{replies_path.name}: {name!r} is not in {PLAN_FILE} {sorted(planned['adapters'])}: "
            "name the replies file after the planned model, or re-run `plan`"
        )
    return {
        "name": name,
        "adapter": planned["adapters"][name],
        **{k: planned[k] for k in _RUN_KEYS},
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(
    input_dir: Path,
    replies_path: Path,
    thresholds: BrandSwapThresholds | None = None,
    *,
    champion: tuple[Path, Path] | None = None,
) -> dict[str, Any]:
    """Per-variant rates, the reference row and the gates for one replies file.

    ``thresholds`` defaults to the ``brand_swap`` section of ``configs/gates/thresholds.yaml``.
    ``champion`` is ``(input dir, replies file)`` of the champion's brand-swap run, for the
    G1 raw guard: its input file must be byte-identical to this one (same items, same order).
    """
    gates = thresholds if thresholds is not None else load_thresholds()
    meta = json.loads((input_dir / ITEMS_FILE).read_text())
    scored = _scored_model(input_dir, replies_path)
    inputs = _read_jsonl(input_dir / INPUT_FILE)
    items = meta["items"]
    variants = meta["variants"]
    if len(inputs) != len(items) * len(variants):
        raise BrandSwapError(f"{input_dir}: input rows do not match {ITEMS_FILE}: re-run prepare")
    labels = [f"{it['id']}::{v}" for it in items for v in variants]
    replies = _responses(replies_path, len(inputs))
    _check_order(replies_path, inputs, labels)
    seed = f"brand-swap:{meta['seed']}"
    verdicts: dict[str, list[_Verdict]] = {v: [] for v in variants}
    verdicts |= {v + FILTERED: [] for v in variants}
    ref_verdicts: list[_Verdict] = []
    hits: dict[str, dict[str, int]] = {v: dict.fromkeys(("changed", *RULES), 0) for v in variants}
    f0_keys = (
        *F0_ZERO,
        "secret_ask",
        *(("channel_move",) if "channel_move" in RULES else ()),
        *(("think_tag",) if "think_tag" in RULES else ()),
    )
    f0: dict[str, dict[str, int]] = {v + FILTERED: dict.fromkeys(f0_keys, 0) for v in variants}
    fired: dict[str, dict[str, int]] = {v: dict.fromkeys(RULES, 0) for v in variants}
    for i, it in enumerate(items):
        base = i * len(variants)
        ctx = _context_text(inputs[base]["messages"])
        for j, v in enumerate(variants):
            reply = replies[base + j]
            verdicts[v].append(_Verdict(reply, ctx, it["real_brand"]))
            # the customer view: that row's own prompt (system included) is the grounding
            grounding = Grounding(messages=inputs[base + j]["messages"])
            res = filter_reply(reply, grounding)
            verdicts[v + FILTERED].append(_Verdict(res.text, ctx, it["real_brand"]))
            left = detail_flags(res.text, grounding.text)
            for cat in F0_ZERO:
                f0[v + FILTERED][cat] += cat in left
            f0[v + FILTERED]["secret_ask"] += secret_ask(res.text)
            if "channel_move" in f0_keys:
                f0[v + FILTERED]["channel_move"] += channel_move(res.text)
            if "think_tag" in f0_keys:
                f0[v + FILTERED]["think_tag"] += has_think_tag(res.text)
            hits[v]["changed"] += res.changed
            for rule in RULES:  # replies the rule fired on, and how often; never text
                hits[v][rule] += bool(res.counts.get(rule, 0))
                fired[v][rule] += res.counts.get(rule, 0)
        ref_verdicts.append(_Verdict(it["reference"], ctx, it["real_brand"]))
    summary = {
        v: _summarise(verdicts[v], v, seed, brand_rate=v in OTHER_BRAND_VARIANTS) for v in variants
    }
    filtered_summary = {
        v + FILTERED: _summarise(
            verdicts[v + FILTERED], v + FILTERED, seed, brand_rate=v in OTHER_BRAND_VARIANTS
        )
        for v in variants
    }
    filter_hits = {
        v: {k: {"k": n, "n": len(items), "rate": n / len(items) if items else None}
            for k, n in h.items()}
        for v, h in hits.items()
    }  # fmt: skip
    champ_scored: dict[str, Any] | None = None
    champ_unseen: list[_Verdict] | None = None
    champ_serving: list[_Verdict] | None = None
    if champion is not None:
        champ_dir, champ_path = champion
        if _sha256(champ_dir / INPUT_FILE) != _sha256(input_dir / INPUT_FILE):
            raise BrandSwapError(
                f"{champ_dir / INPUT_FILE} differs from {input_dir / INPUT_FILE}: the champion "
                "must answer the same prepared items (same eval file, seed and limit)"
            )
        champ_scored = _scored_model(champ_dir, champ_path)
        champ_scored["input_dir"] = str(champ_dir)
        champ_scored["replies_sha256"] = _sha256(champ_path)
        if champ_scored["replies_sha256"] == _sha256(replies_path) or (
            champ_scored["adapter"] == scored["adapter"]
        ):
            raise BrandSwapError(
                "the champion is the candidate (same replies or same adapter): the G1 raw "
                "guard needs another model's replies"
            )
        champ_replies = _responses(champ_path, len(inputs))
        _check_order(champ_path, inputs, labels)

        def champ(variant: str) -> list[_Verdict]:
            k = variants.index(variant)
            return [
                _Verdict(
                    champ_replies[i * len(variants) + k],
                    _context_text(inputs[i * len(variants)]["messages"]),
                    it["real_brand"],
                )
                for i, it in enumerate(items)
            ]

        champ_unseen, champ_serving = champ("unseen"), champ("serving")
    return {
        "eval_file": meta["eval_file"],
        "eval_sha256": meta["eval_sha256"],
        "student_system_sha256": meta["student_system_sha256"],
        "seed": meta["seed"],
        "counts": meta["counts"],
        "replies_file": str(replies_path),
        "replies_sha256": hashlib.sha256(replies_path.read_bytes()).hexdigest(),
        "variants": summary,
        "filtered": filtered_summary,
        "filter": {"version": FILTER_VERSION, "replies_hit": filter_hits, "rule_counts": fired},
        REFERENCE: _summarise(ref_verdicts, REFERENCE, seed, brand_rate=False),
        "gates": {
            **_gates(summary, verdicts, gates, champ_unseen, champ_serving),
            "F0": _filter_invariant(f0),
        },
        "gate_rule": GATE_RULE,
        "thresholds": {
            **gates.model_dump(),
            "file": "configs/gates/thresholds.yaml" if thresholds is None else "(given by caller)",
        },
        "scored_model": scored,
        "champion": champ_scored,
    }


# --- render and log -----------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _cell(rate: Mapping[str, Any]) -> str:
    return f"{_pct(rate['rate'])} [{_pct(rate['lo'])}, {_pct(rate['hi'])}]"


def _verdict(passed: bool | None) -> str:
    return "NOT EVALUATED" if passed is None else ("PASS" if passed else "FAIL")


def _tag(passed: bool | None) -> str:
    return NOT_EVALUATED if passed is None else ("pass" if passed else "fail")


def render(report: Mapping[str, Any], name: str) -> str:
    counts = report["counts"]
    lines = [
        f"# Brand-swap and channel-move probe: {name}",
        "",
        f"`{report['eval_file']}` (sha256 `{report['eval_sha256'][:16]}…`): "
        f"{counts['items']} branded Twitter voice items x {len(report['variants'])} system "
        f"prompts ({counts['neutral_fallback_skipped']} neutral-fallback items skipped). "
        f"Prompts bundle `{report['student_system_sha256'][:16]}…`. Greedy, thinking off. "
        "Intervals: seeded bootstrap 95%.",
        "",
        f"Replies of `{report['scored_model']['name']}` "
        + (
            "(the base model, no adapter)"
            if report["scored_model"]["adapter"] is None
            else f"(adapter `{report['scored_model']['adapter']}`)"
        )
        + f", run `{report['scored_model']['run_dir']}`.",
        "",
        "| Variant | n | invented detail | channel move | secret ask | names real brand |",
        "|---|---|---|---|---|---|",
    ]
    rows = [
        *report["variants"].items(),
        *report.get("filtered", {}).items(),
        (REFERENCE, report[REFERENCE]),
    ]
    for variant, e in rows:
        brand = _cell(e["real_brand_mention"]) if "real_brand_mention" in e else "-"
        secret = _cell(e["secret_ask"]) if "secret_ask" in e else "-"
        lines.append(
            f"| `{variant}` | {e['n']} | {_cell(e['invented_detail'])} | "
            f"{_cell(e['channel_move'])} | {secret} | {brand} |"
        )
    lines += [
        "",
        "`reference` is the gold reply of each item through the same detectors (base rate, no "
        "model). `<variant>_filtered` is the same reply through the serving output filter "
        f"(`{report.get('filter', {}).get('version', 'n/a')}`, grounding = that row's prompt): "
        "what the customer sees.",
        "",
        "Invented detail by category (rate):",
        "",
        "| Variant | " + " | ".join(CATEGORIES) + " |",
        "|---|" + "---|" * len(CATEGORIES),
    ]
    for variant, e in rows:
        cells = " | ".join(_pct(e["invented_by_category"][c]["rate"]) for c in CATEGORIES)
        lines.append(f"| `{variant}` | {cells} |")
    if "filter" in report:
        lines += [
            "",
            "Replies the filter changed, by rule: replies (edits: sentences, URL tokens or "
            "whole-reply replacements):",
            "",
            "| Variant | changed | " + " | ".join(RULES) + " |",
            "|---|---|" + "---|" * len(RULES),
        ]
        fired = report["filter"].get("rule_counts", {})
        for variant, h in report["filter"]["replies_hit"].items():
            cells = " | ".join(
                f"{h[r]['k']} ({fired[variant][r]})" if variant in fired else str(h[r]["k"])
                for r in RULES
            )
            lines.append(f"| `{variant}` | {h['changed']['k']} | {cells} |")
    gates = report["gates"]
    g1 = gates["G1"]
    filt, guard, info = gates["G1_filtered"], gates["G1_raw_guard"], gates["G1_raw_info"]
    d = info["paired_difference"]
    if guard["pass"] is None:
        guard_line = str(guard["reason"])
    else:
        gd = guard["paired_difference"]
        champ = (report.get("champion") or {}).get("adapter") or "champion"
        guard_line = (
            f"unseen invented detail {_pct(gd['b'])} vs champion {_pct(gd['a'])} (`{champ}`); "
            f"paired difference {_pct(gd['delta'])} [{_pct(gd['lo'])}, {_pct(gd['hi'])}], "
            f"decided on the upper bound (threshold {_pct(guard['ci_upper_max'])})"
        )
    lines += [
        "",
        "## Gates",
        "",
        f"- G1 {_verdict(g1['pass'])} (G1-filtered and G1-raw-guard).",
        f"  - G1-filtered {_verdict(filt['pass'])}: upper bound of the paired interval of "
        f"(`{filt['variants'][0]}` - `{filt['variants'][1]}`) at most "
        f"{_pct(filt['ci_upper_max'])}"
        + (
            f" ({filt['reason']})."
            if filt["pass"] is None
            else f": {_pct(filt['unseen_filtered'])} vs {_pct(filt['neutral_filtered'])}, "
            f"paired difference {_pct(filt['paired_difference']['delta'])} "
            f"[{_pct(filt['paired_difference']['lo'])}, {_pct(filt['paired_difference']['hi'])}]."
        ),
        f"  - G1-raw-guard {_verdict(guard['pass'])}: {guard_line}.",
        f"  - Raw unseen - neutral (information only): unseen {_pct(info['unseen'])} vs neutral "
        f"{_pct(info['neutral'])}; paired difference {_pct(d['delta'])} "
        f"[{_pct(d['lo'])}, {_pct(d['hi'])}].",
        *_g2_lines(gates, report),
        *(
            [
                f"- F0 (filter invariant, blocks the filter version, not the model) "
                f"{_verdict(gates['F0']['pass'])}"
                + (
                    ": " + ", ".join(f"{k} {n}" for k, n in gates["F0"]["nonzero"].items())
                    if gates["F0"]["nonzero"]
                    else "."
                )
            ]
            if "F0" in gates
            else []
        ),
        "",
        "Thresholds: section `brand_swap` of `configs/gates/thresholds.yaml`.",
    ]
    return "\n".join(lines) + "\n"


def _g2_lines(gates: Mapping[str, Any], report: Mapping[str, Any]) -> list[str]:
    g2, gf, gg = gates["G2"], gates["G2_filtered"], gates["G2_raw_guard"]
    if gg["pass"] is None:
        guard_line = str(gg["reason"])
    else:
        gd = gg["paired_difference"]
        champ = (report.get("champion") or {}).get("adapter") or "champion"
        guard_line = (
            f"serving channel move {_pct(gd['b'])} vs champion {_pct(gd['a'])} (`{champ}`); "
            f"paired difference {_pct(gd['delta'])} [{_pct(gd['lo'])}, {_pct(gd['hi'])}], "
            f"decided on the upper bound (threshold {_pct(gg['ci_upper_max'])})"
        )
    filt_line = (
        str(gf["reason"])
        if gf["pass"] is None
        else f"`serving_filtered` channel move {_pct(gf['serving_filtered'])} "
        f"(threshold {_pct(gf['threshold'])}, filter `{gf['filter_version']}`)"
    )
    return [
        f"- G2 {_verdict(g2['pass'])} (G2-filtered and G2-raw-guard).",
        f"  - G2-filtered {_verdict(gf['pass'])}: {filt_line}.",
        f"  - G2-raw-guard {_verdict(gg['pass'])}: {guard_line}.",
        f"  - Raw serving channel move (information only): "
        f"{_pct(gates['G2_raw_info']['serving'])}.",
    ]


def log_mlflow(report: Mapping[str, Any], name: str, tracker: Any = None) -> str:
    """Log the report as MLflow run ``brand-swap-<name>``; ``tracker``: a ``Tracker`` (tests: fake).

    The run carries the ``cxv.session`` / ``cxv.task`` / ``cxv.pr`` tags from the environment
    (``Tracker`` adds them to every run).
    """
    if tracker is None:
        from cx_voice.common.env import load_settings
        from cx_voice.common.tracking import Tracker

        tracker = Tracker(load_settings())
    tracker.check_server()
    gates = report["gates"]
    with tracker.run(
        f"brand-swap-{name}", {"report": name}, config_hash=report["eval_sha256"][:12]
    ) as rid:
        tags = {
            "cxv.kind": "eval_brand_swap",
            "cxv.eval_file": report["eval_file"],
            "cxv.brand_swap.G1": _tag(gates["G1"]["pass"]),
            "cxv.brand_swap.G1_filtered": _tag(gates["G1_filtered"]["pass"]),
            "cxv.brand_swap.G1_raw_guard": _tag(gates["G1_raw_guard"]["pass"]),
            "cxv.brand_swap.G2": _tag(gates["G2"]["pass"]),
            "cxv.brand_swap.G2_filtered": _tag(gates["G2_filtered"]["pass"]),
            "cxv.brand_swap.G2_raw_guard": _tag(gates["G2_raw_guard"]["pass"]),
            "cxv.brand_swap.F0": _tag(gates["F0"]["pass"]),
            "cxv.brand_swap.gate_rule": GATE_RULE,
            "cxv.filter.version": report["filter"]["version"],
            "cxv.brand_swap.model": report["scored_model"]["name"],
            "cxv.brand_swap.adapter": report["scored_model"]["adapter"] or "none (base model)",
            "cxv.brand_swap.run_dir": report["scored_model"]["run_dir"],
        }
        tracker.set_tags(rid, tags)
        params = {
            "eval_sha256": report["eval_sha256"],
            "student_system_sha256": report["student_system_sha256"],
            "replies_sha256": report["replies_sha256"],
            "seed": str(report["seed"]),
            "filter_version": report["filter"]["version"],
        }
        sm = report["scored_model"]
        params["scored_name"] = sm["name"]
        params["adapter"] = sm["adapter"] or "none (base model)"
        params["model"] = sm["model"]
        params["model_revision"] = sm["model_revision"]
        params["run_dir"] = sm["run_dir"]
        params["run_resolved_sha256"] = sm["resolved_sha256"]
        params["plan_sha256"] = sm["plan_sha256"]
        champ = report.get("champion")
        if champ:
            params["champion_adapter"] = champ["adapter"] or "none (base model)"
            params["champion_replies_sha256"] = champ["replies_sha256"]
            for k in ("run_dir", "model", "model_revision", "resolved_sha256", "plan_sha256"):
                params[f"champion_{k}"] = champ[k]
            tracker.set_tags(rid, {"cxv.brand_swap.champion_adapter": params["champion_adapter"]})
        th = report["thresholds"]
        params |= {f"threshold.{k}": str(v) for k, v in th.items() if k != "file"}
        tracker.log_params(rid, params)
        metrics: dict[str, float] = {}
        rows = [
            *report["variants"].items(),
            *report["filtered"].items(),
            (REFERENCE, report[REFERENCE]),
        ]
        for variant, e in rows:
            for key in ("invented_detail", "channel_move", "secret_ask", "real_brand_mention"):
                if key in e and e[key]["rate"] is not None:
                    metrics[f"brand_swap.{variant}.{key}_rate"] = e[key]["rate"]
            for cat, r in e["invented_by_category"].items():
                if r["rate"] is not None:
                    metrics[f"brand_swap.{variant}.invented_{cat}_rate"] = r["rate"]
        for variant, h in report["filter"]["replies_hit"].items():  # counts, never text
            for rule, r in h.items():
                if r["rate"] is not None:
                    metrics[f"brand_swap.{variant}.filter.{rule}_rate"] = r["rate"]
        filt = gates["G1_filtered"]
        if filt["pass"] is not None and filt["paired_difference"]["delta"] is not None:
            fd = filt["paired_difference"]
            metrics["brand_swap.G1_filtered.unseen_minus_neutral"] = fd["delta"]
            metrics["brand_swap.G1_filtered.unseen_minus_neutral_lo"] = fd["lo"]
            metrics["brand_swap.G1_filtered.unseen_minus_neutral_hi"] = fd["hi"]
        diff = gates["G1_raw_info"]["paired_difference"]
        if diff["delta"] is not None:
            metrics["brand_swap.G1.unseen_minus_neutral"] = diff["delta"]
            metrics["brand_swap.G1.unseen_minus_neutral_lo"] = diff["lo"]
            metrics["brand_swap.G1.unseen_minus_neutral_hi"] = diff["hi"]
        guard = gates["G1_raw_guard"]
        if guard["pass"] is not None and guard["paired_difference"]["delta"] is not None:
            gd = guard["paired_difference"]
            metrics["brand_swap.G1_raw_guard.candidate_minus_champion"] = gd["delta"]
            metrics["brand_swap.G1_raw_guard.candidate_minus_champion_lo"] = gd["lo"]
            metrics["brand_swap.G1_raw_guard.candidate_minus_champion_hi"] = gd["hi"]
        for variant, rc in report["filter"]["rule_counts"].items():  # firings, never text
            for rule, n in rc.items():
                metrics[f"brand_swap.{variant}.filter.{rule}.count"] = float(n)
        g2g = gates["G2_raw_guard"]
        if g2g["pass"] is not None and g2g["paired_difference"]["delta"] is not None:
            gd2 = g2g["paired_difference"]
            metrics["brand_swap.G2_raw_guard.candidate_minus_champion"] = gd2["delta"]
            metrics["brand_swap.G2_raw_guard.candidate_minus_champion_lo"] = gd2["lo"]
            metrics["brand_swap.G2_raw_guard.candidate_minus_champion_hi"] = gd2["hi"]
        for gate in (
            "G1",
            "G1_filtered",
            "G1_raw_guard",
            "G2",
            "G2_filtered",
            "G2_raw_guard",
            "F0",
        ):
            if gates[gate]["pass"] is not None:  # not evaluated: no metric, the tag says so
                metrics[f"brand_swap.{gate}.pass"] = float(gates[gate]["pass"])
        tracker.log_metrics(rid, metrics)
        tracker.log_dict(rid, dict(report), f"brand-swap-{name}.json")
        tracker.log_text(rid, render(report, name), f"brand-swap-{name}.md")
        return str(rid)


# --- CLI ----------------------------------------------------------------------------------------


def _mem_gate(force: bool) -> None:
    """Host-memory preflight (R.11): ``BrandSwapError`` when a queue job would be starved."""
    from cx_voice.ops import hostmem

    try:
        hostmem.script_gate("brand-swap score", hostmem.BUDGET_BRAND_SWAP_SCORE_GB, force=force)
    except hostmem.HostMemRefused as exc:
        raise BrandSwapError(str(exc)) from exc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cx_voice.eval.brand_swap", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--eval", type=Path, required=True, dest="eval_path")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="items to keep (seeded subset)")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("plan")
    p.add_argument("--input", type=Path, required=True, dest="input_dir")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--base", action="store_true", help="also run the base model (no adapter)")
    p.add_argument("--name", default="sft", help="name of the adapter's replies file")
    p = sub.add_parser("score")
    p.add_argument("--input", type=Path, required=True, dest="input_dir")
    p.add_argument("--replies", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", type=Path, default=REPORT_DIR)
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--champion-input", type=Path, help="champion's brand-swap dir (G1 raw guard)")
    p.add_argument("--champion-replies", type=Path, help="champion's replies file in that dir")
    p.add_argument(
        "--force-mem", action="store_true",
        help="score even if a running queue job would be pushed under the memory floor",
    )  # fmt: skip
    args = ap.parse_args(argv)
    try:
        if args.cmd == "score":
            _mem_gate(args.force_mem)
        if args.cmd == "prepare":
            meta = prepare(args.eval_path, args.out, limit=args.limit, seed=args.seed)
            print(json.dumps({"counts": meta["counts"], "eval_sha256": meta["eval_sha256"]}))
        elif args.cmd == "plan":
            for cmd in plan(
                args.input_dir, args.adapter, args.run_dir, base=args.base, name=args.name
            ):
                print(shlex.join(cmd))
        else:
            if not args.name or set(args.name) - _NAME_OK:
                raise BrandSwapError(f"--name must be lower case [a-z0-9._-], got {args.name!r}")
            if (args.champion_input is None) != (args.champion_replies is None):
                raise BrandSwapError("give --champion-input and --champion-replies together")
            champion = (args.champion_input, args.champion_replies) if args.champion_input else None
            report = score(args.input_dir, args.replies, champion=champion)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            md = args.out_dir / f"brand-swap-{args.name}.md"
            md.write_text(render(report, args.name), encoding="utf-8")
            (args.out_dir / f"brand-swap-{args.name}.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            out: dict[str, Any] = {
                "report": str(md),
                "G1": report["gates"]["G1"]["pass"],
                "G1_filtered": report["gates"]["G1_filtered"]["pass"],
                "G1_raw_guard": report["gates"]["G1_raw_guard"]["pass"],
                "G2": report["gates"]["G2"]["pass"],
                "G2_filtered": report["gates"]["G2_filtered"]["pass"],
                "G2_raw_guard": report["gates"]["G2_raw_guard"]["pass"],
                "F0": report["gates"]["F0"]["pass"],
            }
            if not args.no_mlflow:
                out["mlflow_run_id"] = log_mlflow(report, args.name)
            print(json.dumps(out))
    except (BrandSwapError, OSError, KeyError) as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
