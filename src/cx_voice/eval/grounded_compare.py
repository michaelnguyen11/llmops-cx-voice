"""Grounded comparison report (task G.7, ADR-018): plain vs grounded voice model, same eval set.

Inputs: a grounded eval file (``EvalItem`` rows with ``expected_behavior``; other rows are
ignored) and two or more replies files, JSONL ``{"id", "reply"}``, one row per grounded item id,
each named on the command line (``--replies plain=... --replies grounded=...``; an optional third,
e.g. Phase 0 hosted RAG answers, uses the same format). Every model was given the same rendered
prompts (documents in the last user message, spec 2.7); generation is not done here.

Output: ``<out>/grounded-compare-<name>.md`` and ``.json``: per model the L1 hard limit
(``raw_url`` and ``bad_link``, flagged), abstention accuracy overall and by domain, false-abstain
rate, caveat retention, link present / absent rates with their applicable counts, the
``render_links`` flag rates (information),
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
from cx_voice.data import eval_freeze as fz
from cx_voice.eval.grounded_l1 import (
    BEHAVIORS,
    BY_DOMAIN,
    EXPECTED,
    HARD_LIMITS,
    MD2D,
    RATE_BY_NAME,
    UNKNOWN_DOMAIN,
    ItemCheck,
    domain_of,
    grounded_items,
    l1_report,
    run_l1,
)
from cx_voice.eval.grounded_l2 import NOT_SAMPLED, L2Score, l2_report

MANIFEST_NAMES: Final = ("manifest.json",)
"""Looked up next to the eval file and one level up (``grounded/manifest.json`` of a build)."""

BOOTSTRAP_RESAMPLES: Final = 2000
BOOTSTRAP_SEED: Final = 0
CI_LEVEL: Final = 0.95
L1_DELTAS: Final = (
    "abstention_accuracy",
    "false_abstain_rate",
    "hedged_answer_rate",
    "answer_accuracy",
    "small_talk_accuracy",
    "caveat_retention",
    "raw_url_rate",
    "bad_link_rate",
    "empty_render_rate",
    "link_present_rate",
    "link_absent_rate",
    "too_many_links_rate",
    "links_not_allowed_rate",
    "bracket_marker_rate",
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
    unknown = [
        i.id
        for i in grounded
        if i.source == MD2D
        and i.expected_behavior in ("answer", "abstain")
        and domain_of(i) == UNKNOWN_DOMAIN
    ]
    if unknown:
        raise PreconditionError(
            f"{path.name}: {len(unknown)} MultiDoc2Dial answer/abstain items have no domain (the "
            f"retrieval query lacks the '(product: <name>)' hint), so abstention by domain cannot "
            f"be reported; first: {unknown[0]}"
        )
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
    resampled deltas, both ends by the same nearest-rank rule (``round(q * (resamples - 1))``).
    Empty input gives ``None`` everywhere.
    """
    n = len(pairs)
    if n == 0:
        return Delta(0, None, None, None, None, None)
    a = sum(p[0] for p in pairs) / n
    b = sum(p[1] for p in pairs) / n
    diffs = [p[1] - p[0] for p in pairs]
    rng = random.Random(seed)
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = stats[round((1 - level) / 2 * (resamples - 1))]
    hi = stats[round((1 + level) / 2 * (resamples - 1))]
    return Delta(n, a, b, b - a, lo, hi)


def _l1_pairs(base: Sequence[ItemCheck], other: Sequence[ItemCheck], metric: str) -> list[Any]:
    m = RATE_BY_NAME[metric]
    return [(float(m.hit(a)), float(m.hit(b))) for a, b in zip(base, other, strict=True)
            if m.applies(a)]  # fmt: skip


def _l2_pairs(base: Sequence[L2Score], other: Sequence[L2Score], metric: str) -> list[Any]:
    """Pairs over items sampled for both models. Fail closed: a failed verdict scores the worst
    value for the model whose verdict failed (:meth:`L2Score.value`); the item is kept."""
    return [(a.value(metric), b.value(metric)) for a, b in zip(base, other, strict=True)
            if a.sampled and b.sampled]  # fmt: skip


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
                "raw_url": sum(1 for c in checks[m] if c.expected == e and c.url_count),
                "bad_link": sum(1 for c in checks[m] if c.expected == e and c.bad_link),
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


def template_for(eval_path: Path) -> dict[str, Any]:
    """The prompt template the eval file was built with: ``template`` of the build manifest
    (next to the eval file or one level up, e.g. ``grounded/manifest.json``) when there is one,
    else this code's :func:`template_info`. ``matches_code`` flags a layout drift."""
    code = template_info()
    for d in (eval_path.parent, eval_path.parent.parent):
        for name in MANIFEST_NAMES:
            path = d / name
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            t = manifest.get("template") if isinstance(manifest, dict) else None
            if isinstance(t, dict) and "id" in t and "sha256" in t:
                return {**t, "source": f"{d.name}/{name}", "matches_code": t == code}
    return {**code, "source": "code (no manifest next to the eval file)", "matches_code": True}


def provisional_banner(status: str) -> str:
    """The first line of a report on a file that is not the final eval of record."""
    return f"PROVISIONAL EVAL ({status}): not the eval of record"


def eval_freeze_status(
    eval_path: Path, runs_dir: Path | None, *, allow_provisional: bool
) -> fz.EvalStatus:
    """Look the eval file up in the freeze index (spec 2.4 Eval): the key by the ``E`` of its name,
    then its sha256 within that key. A non-final status needs ``allow_provisional``; an unreadable
    index always refuses (:class:`PreconditionError`)."""
    try:
        sha = _sha256(eval_path)
    except OSError as exc:
        raise PreconditionError(f"cannot read {eval_path}: {type(exc).__name__}") from exc
    if runs_dir is None:
        raise PreconditionError("no runs directory for the freeze index")
    try:
        status = fz.lookup(fz.FreezeIndex(runs_dir), eval_path.name, sha)
    except fz.FreezeRefused as exc:
        raise PreconditionError(str(exc)) from None
    if status.status != "final" and not allow_provisional:
        raise PreconditionError(
            f"{eval_path.name} is {status.status} in the freeze index (not the final eval of "
            "record); pass --allow-provisional to evaluate it anyway (the report is marked)"
        )
    return status


def _template_text(t: Mapping[str, Any]) -> str:
    text = f"`{t['id']}` sha256 `{str(t['sha256'])[:16]}`"
    text += " (provisional)" if t.get("provisional") else ""
    text += f", from {t['source']}"
    if not t.get("matches_code", True):
        text += " **DIFFERS from the code's template**"
    return text


def _f(x: float | None, pct: bool = True) -> str:
    if x is None:
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.2f}"


def _r(entry: Mapping[str, Any], ci: bool = False) -> str:
    out = f"{_f(entry['rate'])} ({entry['k']}/{entry['n']})"
    if ci and entry.get("lo") is not None:
        out += f" [{entry['lo']:.0%}, {entry['hi']:.0%}]"
    return out


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


_MAIN_RATES: Final = (
    "abstention_accuracy",
    "false_abstain_rate",
    "hedged_answer_rate",
    "answer_accuracy",
    "small_talk_accuracy",
    "caveat_retention",
    "raw_url_rate",
    "bad_link_rate",
    "empty_render_rate",
    "bracket_marker_rate",
)
_LINK_RATES: Final = (
    "link_present_rate",
    "link_absent_rate",
    "too_many_links_rate",
    "links_not_allowed_rate",
)
_PCT_METRICS: Final = frozenset((*L1_DELTAS, "faithful"))


def render_markdown(report: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    names = list(report["models"])
    out = [f"# Grounded eval comparison: {meta['name']}", ""]
    freeze = report.get("eval_freeze") or {}
    if freeze.get("status", "final") != "final":
        out += [f"> **{provisional_banner(freeze['status'])}**", ""]
    out += [
        "Generated by `cxv eval grounded` (task G.7, ADR-018). Rule-based L1 checks and "
        "classifier: `src/cx_voice/eval/grounded_l1.py`; judge: `grounded_l2.py`.",
        "",
    ]
    out += _table(
        ["", ""],
        [
            ["eval file", f"`{meta['eval']['path']}` (sha256 `{meta['eval']['sha256'][:16]}`)"],
            ["prompt template", _template_text(meta["template"])],
            ["grounded items", report["items"]],
            [
                "by expected",
                ", ".join(f"{k} {v}" for k, v in sorted(report["by_expected"].items())),
            ],
            ["by domain", ", ".join(f"{k} {v}" for k, v in report["by_domain"].items())],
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
        + ". `raw_url`: a reply writes no raw URL (one per whitespace-separated token, bare "
        "domains included, a shown chunk's url too); the model links only through `{{link:n}}`. "
        "`bad_link`: a placeholder that does not resolve, on the raw reply (`link_problems`): "
        "malformed, an `n` beyond the shown chunks, or an `n` naming a chunk that is not "
        "linkable. `empty_render`: the reply renders to an empty message even when every linkable "
        "chunk is given a url (a reply of only a bad link, a raw URL, or nothing); emptiness "
        "caused only by a missing offline url does not count. A link on an abstain / small-talk "
        "item and more than 2 links are not hard limits (see the rates below). Replies carry no "
        "citation markers.",
        "",
    ]  # fmt: skip
    rows = []
    for m in names:
        h = report["models"][m]["l1"]["hard_limits"]
        u, b, e = h["raw_url"], h["bad_link"], h["empty_render"]
        by = ", ".join(f"{k} {v}" for k, v in b["by_problem"].items())
        rows.append(
            [
                f"`{m}`",
                u["urls_written"],
                f"{u['items']} items, {u['count']} URLs" + ("" if u["passed"] else " **FAIL**"),
                b["links_written"],
                f"{b['items']} items"
                + (f" ({by})" if by else "")
                + ("" if b["passed"] else " **FAIL**"),
                f"{e['items']} items" + ("" if e["passed"] else " **FAIL**"),
                "pass" if report["models"][m]["l1"]["passed"] else "**FAIL**",
            ]
        )
    out += _table(
        [
            "model",
            "raw URLs written",
            "`raw_url`",
            "links written",
            "`bad_link`",
            "`empty_render`",
            "result",
        ],
        rows,
    )
    for m in failed:
        h = report["models"][m]["l1"]["hard_limits"]
        for k in HARD_LIMITS:
            if h[k]["ids"]:
                out += [f"- `{m}` {k}: first ids " + ", ".join(f"`{i}`" for i in h[k]["ids"][:5])]
    if failed:
        out += [""]
    out += ["## Links (L1)", ""]
    out += [
        "`link_present_rate`: `answer` items whose main supporting chunk is linkable and whose "
        "reply has a `{{link:n}}`. `link_absent_rate`: every other item (main chunk not "
        "linkable, abstain / not covered, small talk) whose reply has none. The count in "
        "brackets is hits / applicable items; with no applicable item the rate is n/a. "
        "Resolution of each `n` is the `bad_link` limit above. `too_many_links_rate` (more "
        "than 2 links, all items) is soft; `links_not_allowed_rate` (a link on an abstain / "
        "small-talk item) is information.",
        "",
    ]
    out += _table(
        ["metric", *[f"`{m}`" for m in names]],
        [[k, *[_r(report["models"][m]["l1"]["rates"][k]) for m in names]] for k in _LINK_RATES],
    )
    out += [
        "Render flags (information only; items whose reply `render_links` flags, over all "
        "items). With MultiDoc2Dial a linkable chunk stores no url, so `link_no_url` is expected "
        "on every link and render does not count against the model. `empty_reply` (a reply of "
        "links and lead-ins alone) always renders empty offline for the same reason: "
        "information, not a limit.",
        "",
    ]
    flags = list(report["models"][names[0]]["l1"]["render_flags"])
    out += _table(
        ["flag", *[f"`{m}`" for m in names]],
        [[f, *[_r(report["models"][m]["l1"]["render_flags"][f]) for m in names]] for f in flags],
    )
    out += ["## Behaviour (L1)", ""]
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
        out += [f"### {k} by domain (Wilson 95% interval)", ""]
        out += _table(
            ["domain", *[f"`{m}`" for m in names]],
            [
                [d, *[_r(report["models"][m]["l1"]["by_domain"][k][d], ci=True) for m in names]]
                for d in doms
            ],
        )
    out += ["## Per expected behaviour", ""]
    out += ["Rows: expected; columns: what the classifier read in the reply.", ""]
    for m in names:
        l1 = report["models"][m]["l1"]
        out += [f"`{m}`", ""]
        out += _table(
            ["expected", *BEHAVIORS, "raw-URL items", "bad-link items"],
            [
                [e, *[l1["confusion"][e][b] for b in BEHAVIORS],
                 l1["hard_by_expected"][e]["raw_url"],
                 l1["hard_by_expected"][e]["bad_link"]]
                for e in EXPECTED
            ],
        )  # fmt: skip
    judged = [m for m in names if "l2" in report["models"][m]]
    if judged:
        out += ["## L2 judge (absolute scores)", ""]
        if len(judged) < len(names):
            out += ["Not judged: " + ", ".join(f"`{m}`" for m in names if m not in judged), ""]
        out += [
            "Fail closed: rates and means are over the sampled items, a failed verdict counting "
            "as not faithful and 1/5; the valid-only value follows in brackets. `faithful`: every "
            "claim (a link included) backed by a shown document.",
            "",
        ]
        rows = []
        for m in judged:
            l2 = report["models"][m]["l2"]
            rows.append(
                [f"`{m}`", f"{l2['judged']}/{l2['sampled']}", l2["failed"],
                 f"{_f(l2['faithful_rate'])} ({_f(l2['faithful_rate_valid'])})",
                 f"{_f(l2['human_likeness_mean'], False)} "
                 f"({_f(l2['human_likeness_mean_valid'], False)})",
                 f"{_f(l2['correctness_mean'], False)} ({_f(l2['correctness_mean_valid'], False)})",
                 ", ".join(f"{k} {v}" for k, v in l2["failed_by_reason"].items()) or "none"]
            )  # fmt: skip
        out += _table(
            [
                "model",
                "judged/sampled",
                "failed",
                "faithful (valid)",
                "human-likeness 1-5 (valid)",
                "correctness 1-5 (valid)",
                "failures by reason",
            ],
            rows,
        )
        for m in judged:
            by = report["models"][m]["l2"]["by_expected"]
            out += [f"`{m}` by expected behaviour (fail closed)", ""]
            out += _table(
                ["expected", "judged/sampled", "faithful", "human-likeness", "correctness"],
                [[e, f"{v['judged']}/{v['sampled']}", _f(v["faithful_rate"]),
                  _f(v["human_likeness_mean"], False), _f(v["correctness_mean"], False)]
                 for e, v in by.items()],
            )  # fmt: skip
    if report["deltas"]:
        b = report["bootstrap"]
        out += [
            f"## Deltas vs `{report['baseline']}`",
            "",
            f"Paired bootstrap over items, {b['resamples']} resamples, seed {b['seed']}, "
            f"{b['level']:.0%} interval. `*`: the interval excludes 0. Rate deltas are "
            "differences of shares (+0.100 = +10 percentage points); L2 1-5 scores in points. "
            "L2 deltas use the items sampled for both models; a failed verdict scores the worst "
            "value for the model whose verdict failed.",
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
        "- The behaviour classifier is rule-based: a hold / check / no-information / escalation "
        "phrase is `abstain`, or `hedged_answer` when the reply also has content (a URL, a "
        "digit, a caveat, an instruction or offer, or a statement that is not an ask or request "
        "for the customer's details, filler, small talk, a form of address, an echo or the "
        "agent's own process); greeting / thanks / closing only is `small_talk`. "
        "`hedged_answer` is wrong on abstain items. Hand audit on ABCD hold turns (a removed "
        "source): precision 80/100 `hedged_answer`, 99/100 `abstain` (module docstring). "
        "Run the reference replies as a model to measure the classifier's own error rate.",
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
    runs_dir: Path | None = None
    """``$CXV_RUNS_DIR``: where the freeze index lives (``<runs_dir>/freeze``)."""
    allow_provisional: bool = False
    """Evaluate a provisional, superseded or unregistered eval file (marked in the report)."""


def run(opts: CompareOptions, judge: JudgeFn | None = None) -> tuple[int, dict[str, Any]]:
    """Load, check, (judge), write the report; returns ``(exit code, JSON result)``.

    ``judge`` (optional, :data:`JudgeFn`) may score a sample: unjudged items carry the reason
    ``not_sampled`` and are left out of the means and the paired L2 deltas.
    """
    if not set(opts.name) <= _NAME_OK or not opts.name:
        raise PreconditionError(f"--name must be [a-z0-9-_.]: {opts.name!r}")
    if len(opts.replies) < 1:
        raise PreconditionError("at least one --replies name=path")
    status = eval_freeze_status(
        opts.eval_path, opts.runs_dir, allow_provisional=opts.allow_provisional
    )
    items = load_eval(opts.eval_path)
    ids = [i.id for i in items]
    specs = [parse_replies_spec(s) for s in opts.replies]
    if len({n for n, _ in specs}) != len(specs):
        raise PreconditionError("--replies names must be unique")
    replies = {n: load_replies(p, ids) for n, p in specs}
    meta: dict[str, Any] = {
        "name": opts.name,
        # file names only: local paths do not belong in a committed report
        "eval": {"path": opts.eval_path.name, "sha256": _sha256(opts.eval_path)},
        "replies": {n: {"path": p.name, "sha256": _sha256(p)} for n, p in specs},
        "template": template_for(opts.eval_path),
        "notes": list(opts.notes),
    }
    l2 = None
    if judge is not None:
        l2, meta["judge_text"] = judge(items, replies)
    report = compare(items, replies, l2, seed=opts.seed)
    report["template"] = meta["template"]
    report["eval_freeze"] = status.as_dict()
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
                "raw_url_rate": v["l1"]["rates"]["raw_url_rate"]["rate"],
                "bad_link_rate": v["l1"]["rates"]["bad_link_rate"]["rate"],
                "link_present_rate": v["l1"]["rates"]["link_present_rate"]["rate"],
                "link_absent_rate": v["l1"]["rates"]["link_absent_rate"]["rate"],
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
    "eval_freeze_status",
    "compare",
    "load_eval",
    "load_replies",
    "parse_replies_spec",
    "render_markdown",
    "run",
    "template_for",
    "sampled_scores",
]
