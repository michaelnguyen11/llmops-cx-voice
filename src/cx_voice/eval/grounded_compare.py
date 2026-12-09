"""Grounded comparison report (task G.7, ADR-018): plain vs grounded voice model, same eval set.

Inputs: a grounded eval file (``EvalItem`` rows with ``expected_behavior``; other rows are
ignored) and two or more replies files, JSONL ``{"id", "reply"}``, one row per grounded item id,
each named on the command line (``--replies plain=... --replies grounded=...``; an optional third,
e.g. Phase 0 hosted RAG answers, uses the same format). Every model was given the same rendered
prompts (documents in the last user message, spec 2.7); generation is not done here.

Output: ``<out>/grounded-compare-<name>.md`` and ``.json``: per model the L1 hard limits (flagged),
abstention accuracy overall and by domain, false-abstain rate, caveat retention, citation rate,
the behaviour confusion per ``expected_behavior``, optional L2 judge means, and the deltas of every
other model against the FIRST one with paired bootstrap 95% intervals over items
(:data:`BOOTSTRAP_RESAMPLES` resamples, seeded, deterministic).

Exit codes (spec 1): ``0`` every model passes the hard limits, ``2`` a model fails one (the report
is still written), ``3`` preconditions (unreadable eval or replies, no grounded item, a replies
file that misses an item, has an unknown or repeated id, a bad ``name=path``, judge not ready),
``1`` other errors.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cx_voice.common.rag_prompt import template_info
from cx_voice.common.schemas import EvalItem
from cx_voice.eval.grounded_l1 import (
    BEHAVIORS,
    BY_DOMAIN,
    EXPECTED,
    HARD_LIMITS,
    RATE_BY_NAME,
    ItemCheck,
    grounded_items,
    l1_report,
    run_l1,
)
from cx_voice.eval.grounded_l2 import NOT_SAMPLED, L2Score, l2_report

BOOTSTRAP_RESAMPLES: Final = 2000
BOOTSTRAP_SEED: Final = 0
CI_LEVEL: Final = 0.95
L1_DELTAS: Final = (
    "abstention_accuracy",
    "false_abstain_rate",
    "answer_accuracy",
    "small_talk_accuracy",
    "citation_rate",
    "caveat_retention",
    "url_rate",
    "bad_citation_rate",
)
L2_DELTAS: Final = ("faithful", "human_likeness", "correctness")
EXIT_OK, EXIT_ERROR, EXIT_GATE_FAILED, EXIT_REFUSED = 0, 1, 2, 3
_NAME_OK: Final = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-_.")


class PreconditionError(ValueError):
    """Inputs are not usable (exit 3)."""


class ReplyRow(BaseModel):
    """One line of a replies file."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1)
    reply: str


# --- inputs ----------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lines(path: Path) -> list[tuple[int, str]]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PreconditionError(f"cannot read {path}: {type(exc).__name__}") from exc
    return [(n, ln) for n, ln in enumerate(text.splitlines(), 1) if ln.strip()]


def load_eval(path: Path) -> list[EvalItem]:
    """The grounded items of an eval file (validated rows; non-grounded rows are skipped)."""
    items: list[EvalItem] = []
    for n, ln in _lines(path):
        try:
            items.append(EvalItem.model_validate_json(ln))
        except ValidationError as exc:
            raise PreconditionError(
                f"{path}:{n}: not an eval item ({exc.error_count()} errors)"
            ) from None
    grounded = grounded_items(items)
    if not grounded:
        raise PreconditionError(f"{path}: no grounded eval item (expected_behavior)")
    ids = [i.id for i in grounded]
    if len(set(ids)) != len(ids):
        raise PreconditionError(f"{path}: repeated eval item ids")
    return grounded


def load_replies(path: Path, ids: Sequence[str]) -> dict[str, str]:
    """``id -> reply``; exactly one row per eval id (missing, unknown or repeated ids refuse)."""
    want = set(ids)
    out: dict[str, str] = {}
    for n, ln in _lines(path):
        try:
            row = ReplyRow.model_validate_json(ln)
        except ValidationError as exc:
            raise PreconditionError(
                f"{path}:{n}: not {{id, reply}} ({exc.error_count()} errors)"
            ) from None
        if row.id in out:
            raise PreconditionError(f"{path}:{n}: repeated id {row.id}")
        if row.id not in want:
            raise PreconditionError(f"{path}:{n}: id {row.id} is not a grounded eval item")
        out[row.id] = row.reply
    missing = [i for i in ids if i not in out]
    if missing:
        raise PreconditionError(f"{path}: {len(missing)} eval items have no reply ({missing[0]})")
    return out


def parse_replies_spec(spec: str) -> tuple[str, Path]:
    """``name=path``; ``name`` is lower-case ``[a-z0-9-_.]`` (used in the report)."""
    name, sep, path = spec.partition("=")
    if not sep or not name or not path or not set(name) <= _NAME_OK:
        raise PreconditionError(f"--replies must be name=path with name in [a-z0-9-_.]: {spec!r}")
    return name, Path(path)


# --- bootstrap -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Delta:
    """``b - a`` of the means over paired items, with a percentile bootstrap interval."""

    n: int
    a: float | None
    b: float | None
    delta: float | None
    lo: float | None
    hi: float | None

    def as_dict(self) -> dict[str, Any]:
        return {"n": self.n, "a": self.a, "b": self.b, "delta": self.delta, "lo": self.lo,
                "hi": self.hi}  # fmt: skip


def bootstrap_delta(
    pairs: Sequence[tuple[float, float]],
    *,
    seed: str,
    resamples: int = BOOTSTRAP_RESAMPLES,
    level: float = CI_LEVEL,
) -> Delta:
    """Paired percentile bootstrap of ``mean(b) - mean(a)`` over items.

    Items are resampled with replacement ``resamples`` times with ``random.Random(seed)`` (a
    string seed is hashed with SHA-512 by ``random``, so the result does not depend on
    ``PYTHONHASHSEED``). The interval is the ``(1-level)/2`` and ``(1+level)/2`` quantiles of the
    resampled deltas (nearest rank). Empty input gives ``None`` everywhere.
    """
    n = len(pairs)
    if n == 0:
        return Delta(0, None, None, None, None, None)
    a = sum(p[0] for p in pairs) / n
    b = sum(p[1] for p in pairs) / n
    diffs = [p[1] - p[0] for p in pairs]
    rng = random.Random(seed)
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = stats[int((1 - level) / 2 * (resamples - 1))]
    hi = stats[int(round((1 + level) / 2 * (resamples - 1)))]
    return Delta(n, a, b, b - a, lo, hi)


def _l1_pairs(base: Sequence[ItemCheck], other: Sequence[ItemCheck], metric: str) -> list[Any]:
    m = RATE_BY_NAME[metric]
    return [(float(m.hit(a)), float(m.hit(b))) for a, b in zip(base, other, strict=True)
            if m.applies(a)]  # fmt: skip


def _l2_value(s: L2Score, metric: str) -> float:
    if metric == "faithful":
        return float(bool(s.faithful))
    value = s.human_likeness if metric == "human_likeness" else s.correctness
    return float(value or 0)


def _l2_pairs(base: Sequence[L2Score], other: Sequence[L2Score], metric: str) -> list[Any]:
    return [(_l2_value(a, metric), _l2_value(b, metric)) for a, b in zip(base, other, strict=True)
            if a.ok and b.ok]  # fmt: skip


# --- report ----------------------------------------------------------------------------------


def compare(
    items: Sequence[EvalItem],
    replies: Mapping[str, Mapping[str, str]],
    l2: Mapping[str, Sequence[L2Score]] | None = None,
    *,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """The comparison report (JSON-ready). The first model in ``replies`` is the baseline."""
    names = list(replies)
    checks = {m: run_l1(items, replies[m]) for m in names}
    models: dict[str, Any] = {}
    for m in names:
        rep = l1_report(checks[m])
        rep["hard_by_expected"] = {
            e: {
                "urls": sum(1 for c in checks[m] if c.expected == e and c.url_count),
                "citation_out_of_range": sum(
                    1 for c in checks[m] if c.expected == e and c.out_of_range
                ),
            }
            for e in EXPECTED
        }
        models[m] = {"l1": rep}
        if l2 is not None and m in l2:
            models[m]["l2"] = l2_report(l2[m])
    base = names[0]
    deltas: dict[str, dict[str, Any]] = {}
    for m in names[1:]:
        d = {
            k: bootstrap_delta(_l1_pairs(checks[base], checks[m], k), seed=f"{seed}|{m}|{k}")
            for k in L1_DELTAS
        }
        if l2 is not None and base in l2 and m in l2:
            d.update(
                {
                    k: bootstrap_delta(_l2_pairs(l2[base], l2[m], k), seed=f"{seed}|{m}|l2.{k}")
                    for k in L2_DELTAS
                }
            )
        deltas[m] = {k: v.as_dict() for k, v in d.items()}
    domains = Counter(c.domain for c in checks[base])
    return {
        "items": len(items),
        "by_expected": dict(Counter(str(i.expected_behavior) for i in items)),
        "by_domain": dict(sorted(domains.items())),
        "baseline": base,
        "models": models,
        "deltas": deltas,
        "failed_models": [m for m in names if not models[m]["l1"]["passed"]],
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": seed, "level": CI_LEVEL},
        "hard_limits": dict(HARD_LIMITS),
        "template": template_info(),
    }


def _f(x: float | None, pct: bool = True) -> str:
    if x is None:
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.2f}"


def _r(entry: Mapping[str, Any]) -> str:
    return f"{_f(entry['rate'])} ({entry['k']}/{entry['n']})"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


_MAIN_RATES: Final = (
    "abstention_accuracy",
    "false_abstain_rate",
    "answer_accuracy",
    "small_talk_accuracy",
    "citation_rate",
    "uncited_answer_rate",
    "abstain_cites_rate",
    "caveat_retention",
)
_PCT_METRICS: Final = frozenset((*L1_DELTAS, "faithful"))


def render_markdown(report: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    names = list(report["models"])
    out = [f"# Grounded eval comparison: {meta['name']}", ""]
    out += [
        "Generated by `cxv eval grounded` (task G.7, ADR-018). Rule-based L1 checks and "
        "classifier: `src/cx_voice/eval/grounded_l1.py`; judge: `grounded_l2.py`.",
        "",
    ]
    out += _table(
        ["", ""],
        [
            ["eval file", f"`{meta['eval']['path']}` (sha256 `{meta['eval']['sha256'][:16]}`)"],
            ["grounded items", report["items"]],
            [
                "by expected",
                ", ".join(f"{k} {v}" for k, v in sorted(report["by_expected"].items())),
            ],
            ["by domain", ", ".join(f"{k} {v}" for k, v in report["by_domain"].items())],
            ["prompt template", f"`{report['template']['id']}` (provisional)"],
            ["baseline (deltas vs)", f"`{report['baseline']}`"],
            *[
                [f"replies `{m}`", f"`{r['path']}` (sha256 `{r['sha256'][:16]}`)"]
                for m, r in meta["replies"].items()
            ],
            ["judge", meta.get("judge_text", "off (--no-judge)")],
        ],
    )
    out += ["## Hard limits", ""]
    failed = report["failed_models"]
    out += [
        f"**HARD LIMIT FAILED: {', '.join(f'`{m}`' for m in failed)}**" if failed
        else "All models pass the hard limits.",
        "",
        "Limits (max violating items, module constants in `grounded_l1.HARD_LIMITS`): "
        + ", ".join(f"`{k}` {v}" for k, v in report["hard_limits"].items())
        + ". Out of range: a `[n]` with n < 1 or n > number of documents (any `[n]` on a "
        "small-talk item). URLs are counted per whitespace-separated token.",
        "",
    ]  # fmt: skip
    rows = []
    for m in names:
        h = report["models"][m]["l1"]["hard_limits"]
        u, c = h["urls"], h["citation_out_of_range"]
        rows.append(
            [
                f"`{m}`",
                f"{u['items']} items, {u['count']} URLs" + ("" if u["passed"] else " **FAIL**"),
                f"{c['items']} items, {c['markers']} markers"
                + ("" if c["passed"] else " **FAIL**"),
                "pass" if report["models"][m]["l1"]["passed"] else "**FAIL**",
            ]
        )
    out += _table(["model", "URLs written", "citation out of range", "result"], rows)
    for m in failed:
        h = report["models"][m]["l1"]["hard_limits"]
        for k in ("urls", "citation_out_of_range"):
            if h[k]["ids"]:
                out += [f"- `{m}` {k}: first ids " + ", ".join(f"`{i}`" for i in h[k]["ids"][:5])]
    if failed:
        out += [""]
    out += ["## Behaviour and citations (L1)", ""]
    out += _table(
        ["metric", *[f"`{m}`" for m in names]],
        [[k, *[_r(report["models"][m]["l1"]["rates"][k]) for m in names]] for k in _MAIN_RATES],
    )
    for k in BY_DOMAIN:
        doms = sorted(
            d
            for d, v in report["models"][names[0]]["l1"]["by_domain"][k].items()
            if v["n"]  # n depends on the items only, so it is the same for every model
        )
        out += [f"### {k} by domain", ""]
        out += _table(
            ["domain", *[f"`{m}`" for m in names]],
            [[d, *[_r(report["models"][m]["l1"]["by_domain"][k][d]) for m in names]] for d in doms],
        )
    out += ["## Per expected behaviour", ""]
    out += ["Rows: expected; columns: what the classifier read in the reply.", ""]
    for m in names:
        l1 = report["models"][m]["l1"]
        out += [f"`{m}`", ""]
        out += _table(
            ["expected", *BEHAVIORS, "URL items", "out-of-range items"],
            [
                [e, *[l1["confusion"][e][b] for b in BEHAVIORS],
                 l1["hard_by_expected"][e]["urls"],
                 l1["hard_by_expected"][e]["citation_out_of_range"]]
                for e in EXPECTED
            ],
        )  # fmt: skip
    judged = [m for m in names if "l2" in report["models"][m]]
    if judged:
        out += ["## L2 judge (absolute scores)", ""]
        if len(judged) < len(names):
            out += ["Not judged: " + ", ".join(f"`{m}`" for m in names if m not in judged), ""]
        rows = []
        for m in judged:
            l2 = report["models"][m]["l2"]
            rows.append(
                [f"`{m}`", f"{l2['judged']}/{l2['sampled']}", _f(l2["faithful_rate"]),
                 _f(l2["human_likeness_mean"], False), _f(l2["correctness_mean"], False),
                 ", ".join(f"{k} {v}" for k, v in l2["failed"].items()) or "none"]
            )  # fmt: skip
        out += _table(
            [
                "model",
                "judged/sampled",
                "faithful",
                "human-likeness (1-5)",
                "correctness (1-5)",
                "failed",
            ],
            rows,
        )
        for m in judged:
            by = report["models"][m]["l2"]["by_expected"]
            out += [f"`{m}` by expected behaviour", ""]
            out += _table(
                ["expected", "judged", "faithful", "human-likeness", "correctness"],
                [[e, v["judged"], _f(v["faithful_rate"]), _f(v["human_likeness_mean"], False),
                  _f(v["correctness_mean"], False)] for e, v in by.items()],
            )  # fmt: skip
    if report["deltas"]:
        b = report["bootstrap"]
        out += [
            f"## Deltas vs `{report['baseline']}`",
            "",
            f"Paired bootstrap over items, {b['resamples']} resamples, seed {b['seed']}, "
            f"{b['level']:.0%} interval. `*`: the interval excludes 0. Rate deltas are "
            "differences of shares (+0.100 = +10 percentage points); L2 1-5 scores in points. "
            "L2 deltas use the items judged for both models.",
            "",
        ]
        for m, d in report["deltas"].items():
            out += [f"`{m}` - `{report['baseline']}`", ""]
            rows = []
            for k, v in d.items():
                pct = k in _PCT_METRICS
                sig = v["lo"] is not None and (v["lo"] > 0 or v["hi"] < 0)
                rows.append(
                    [k, v["n"], _f(v["a"], pct), _f(v["b"], pct),
                     ("" if v["delta"] is None else f"{v['delta']:+.3f}") + (" *" if sig else ""),
                     "n/a" if v["lo"] is None else f"[{v['lo']:+.3f}, {v['hi']:+.3f}]"]
                )  # fmt: skip
            out += _table(["metric", "n", "baseline", "model", "delta", "95% CI"], rows)
    out += ["## Notes", ""]
    out += [f"- {n}" for n in meta.get("notes", [])]
    out += [
        "- The behaviour classifier is rule-based (hold / check / no-information / escalation "
        "phrases without a citation = abstain; greeting / thanks / closing only = small talk). "
        "Run the reference replies as a model to measure its own error rate.",
        "- Domain: MultiDoc2Dial domain from the retrieval query's product hint, else the source. "
        "MultiDoc2Dial small-talk items have no retrieval: `multidoc2dial:unknown`.",
        "- Caveat retention counts any caveat marker in the reply, not the same condition; "
        "whether the condition is right is the judge's `correctness`.",
        "- L2 here is per-reply absolute scores on the Claude subscription (`claude_cli`); it is "
        "not a gate judge (ADR-016). Pairwise L2 and `cxv gate` are M4 (4.2-4.4).",
        "",
    ]
    return "\n".join(out)


# --- run -------------------------------------------------------------------------------------

JudgeFn = Callable[
    [Sequence[EvalItem], Mapping[str, Mapping[str, str]]],
    tuple[Mapping[str, Sequence[L2Score]], str],
]
"""``(items, replies) -> (model -> scores aligned to items, text describing the judge)``."""


@dataclass
class CompareOptions:
    eval_path: Path
    replies: Sequence[str]
    out_dir: Path
    name: str
    seed: int = BOOTSTRAP_SEED
    notes: Sequence[str] = ()


def run(opts: CompareOptions, judge: JudgeFn | None = None) -> tuple[int, dict[str, Any]]:
    """Load, check, (judge), write the report; returns ``(exit code, JSON result)``.

    ``judge`` (optional, :data:`JudgeFn`) may score a sample: unjudged items carry the reason
    ``not_sampled`` and are left out of the means and the paired L2 deltas.
    """
    if not set(opts.name) <= _NAME_OK or not opts.name:
        raise PreconditionError(f"--name must be [a-z0-9-_.]: {opts.name!r}")
    if len(opts.replies) < 1:
        raise PreconditionError("at least one --replies name=path")
    items = load_eval(opts.eval_path)
    ids = [i.id for i in items]
    specs = [parse_replies_spec(s) for s in opts.replies]
    if len({n for n, _ in specs}) != len(specs):
        raise PreconditionError("--replies names must be unique")
    replies = {n: load_replies(p, ids) for n, p in specs}
    meta: dict[str, Any] = {
        "name": opts.name,
        "eval": {"path": str(opts.eval_path), "sha256": _sha256(opts.eval_path)},
        "replies": {n: {"path": str(p), "sha256": _sha256(p)} for n, p in specs},
        "notes": list(opts.notes),
    }
    l2 = None
    if judge is not None:
        l2, meta["judge_text"] = judge(items, replies)
    report = compare(items, replies, l2, seed=opts.seed)
    report["meta"] = meta
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    md = opts.out_dir / f"grounded-compare-{opts.name}.md"
    js = opts.out_dir / f"grounded-compare-{opts.name}.json"
    md.write_text(render_markdown(report, meta), encoding="utf-8")
    js.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    failed = report["failed_models"]
    payload = {
        "status": "hard_limit_failed" if failed else "ok",
        "report": str(md),
        "json": str(js),
        "items": report["items"],
        "failed_models": failed,
        "models": {
            m: {
                "passed": v["l1"]["passed"],
                "abstention_accuracy": v["l1"]["rates"]["abstention_accuracy"]["rate"],
                "false_abstain_rate": v["l1"]["rates"]["false_abstain_rate"]["rate"],
                "citation_rate": v["l1"]["rates"]["citation_rate"]["rate"],
                "caveat_retention": v["l1"]["rates"]["caveat_retention"]["rate"],
            }
            for m, v in report["models"].items()
        },
    }
    return (EXIT_GATE_FAILED if failed else EXIT_OK), payload


def sampled_scores(
    items: Sequence[EvalItem], judged: Mapping[str, Sequence[L2Score]]
) -> dict[str, list[L2Score]]:
    """Align judge scores of a sample to all items; unjudged items are ``not_sampled``."""
    out: dict[str, list[L2Score]] = {}
    for m, scores in judged.items():
        by_id = {s.id: s for s in scores}
        out[m] = [
            by_id.get(i.id) or L2Score(i.id, str(i.expected_behavior), reason=NOT_SAMPLED)
            for i in items
        ]
    return out


__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "CompareOptions",
    "Delta",
    "PreconditionError",
    "bootstrap_delta",
    "compare",
    "load_eval",
    "load_replies",
    "parse_replies_spec",
    "render_markdown",
    "run",
    "sampled_scores",
]
