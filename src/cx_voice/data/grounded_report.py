"""Grounded pilot report (task G.4): ``reports/data/grounded-pilot.md`` from a build directory.

Reads ``grounded/manifest.json`` and the grounded JSONL files written by the variants stage
(:mod:`cx_voice.data.variants`) and writes a Markdown report: variant counts, drops by reason,
domain x variant, not_covered origin and filler shares, chunk counts per variant, hold-text reuse,
``min_grounded_share``, rendered examples per variant (the student view exactly as trained: the
last user message with its documents block, then the target) and the open items, including the
train/serve gap of the PROVISIONAL prompt layout.

Usage::

    uv run python -m cx_voice.data.grounded_report <build dir> reports/data/grounded-pilot.md \\
        [--title ...] [--note ...]...

Host code: standard library and the row contracts only.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from cx_voice.common.schemas import EvalItem, SFTRow
from cx_voice.data.variants import (
    GROUNDED_MANIFEST,
    GROUNDED_SFT_DEV,
    GROUNDED_SFT_TRAIN,
    grounded_eval_path,
)

VARIANTS: Final = ("grounded", "not_covered", "small_talk")
EXAMPLES_PER_VARIANT: Final = 20
EXAMPLE_SEED: Final = 1
MAX_EXAMPLE_CHARS: Final = 4000
"""An example's user message longer than this is cut in the REPORT only (marked)."""
PRODUCTION_TOP_K: Final = 20


def _pct(n: float, d: float) -> str:
    return f"{n / d:.1%}" if d else "n/a"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _read_rows(path: Path, model: type[SFTRow] | type[EvalItem]) -> list[Any]:
    if not path.exists():
        return []
    return [model.model_validate_json(ln) for ln in path.read_text("utf-8").splitlines() if ln]


def _fence(text: str) -> list[str]:
    fence = "````" if "```" in text else "```"
    return [f"{fence}text", text, fence]


def _example(row: SFTRow | EvalItem, hold_sources: Mapping[str, str]) -> list[str]:
    variant: str | None
    if isinstance(row, SFTRow):
        variant, prompt, target = row.variant, row.messages[:-1], row.messages[-1].content
    else:
        variant, prompt, target = row.expected_behavior, row.context, row.reference
    last = prompt[-1].content
    if len(last) > MAX_EXAMPLE_CHARS:
        cut = len(last) - MAX_EXAMPLE_CHARS
        last = f"{last[:MAX_EXAMPLE_CHARS]}\n[... {cut} characters cut in this report only]"
    turns = sum(1 for m in prompt if m.role in ("user", "assistant"))
    rec = row.retrieval
    extra = ""
    if rec is not None:
        extra = (
            f"; k {rec.top_k}; distractor ids {len(rec.distractor_ids or [])}; "
            f"removed ids {len(rec.removed_ids or [])}"
        )
    hold = hold_sources.get(row.id)
    if hold:
        extra += f"; target = ABCD hold turn `{hold}`; license `{row.license}`"
    head = (
        f"**`{row.id}`** ({variant}; {len(row.rag_context or [])} chunks; "
        f"{turns - 1} earlier turns not shown{extra})"
    )
    return [head, "", "Last user message:", "", *_fence(last), "", "Target:", "", *_fence(target)]


def _examples(rows: Sequence[SFTRow | EvalItem], variant: str, n: int) -> list[SFTRow | EvalItem]:
    pool = [
        r
        for r in rows
        if (r.variant if isinstance(r, SFTRow) else r.expected_behavior)
        == (variant if isinstance(r, SFTRow) else _BEHAVIOR[variant])
    ]
    pool.sort(key=lambda r: r.id)
    return random.Random(f"{EXAMPLE_SEED}:{variant}").sample(pool, min(n, len(pool)))


_BEHAVIOR = {"grounded": "answer", "not_covered": "abstain", "small_talk": "small_talk"}


def _sum_split(m: Mapping[str, Mapping[str, int]], key: str) -> int:
    return sum(per.get(key, 0) for per in m.values())


def render_report(
    build_dir: Path,
    *,
    title: str = "Grounded pilot: variants (task G.4)",
    notes: Sequence[str] = (),
    examples: int = EXAMPLES_PER_VARIANT,
) -> str:
    m = json.loads((build_dir / GROUNDED_MANIFEST).read_text("utf-8"))
    ev = int(m["eval_version"])
    train = _read_rows(build_dir / GROUNDED_SFT_TRAIN, SFTRow)
    dev = _read_rows(build_dir / GROUNDED_SFT_DEV, SFTRow)
    items = _read_rows(build_dir / grounded_eval_path(ev), EvalItem)
    t = m["template"]
    c = m["constants"]
    out: list[str] = [f"# {title}", ""]
    out += [
        "Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is real "
        "human agent text; Claude only labelled chunks (G.3) and chose where `[n]` markers go "
        "in grounded train/dev targets (G.5, section Citations).",
        "",
    ]
    if t.get("provisional"):
        out += [
            f"> **PROVISIONAL prompt layout** `{t['id']}` (sha256 `{t['sha256'][:16]}...`): not "
            "OSCAR's production layout. A layout change re-renders these rows (new `vN`, retrain).",
            "",
        ]
    if notes:
        out += ["## Run notes", "", *(f"- {n}" for n in notes), ""]
    out += ["## Settings", ""]
    out += _table(
        ["setting", "value"],
        [
            ["template", f"`{t['id']}` sha256 `{t['sha256']}`, provisional {t['provisional']}"],
            ["retriever top_k (k per row)", m["top_k"]],
            ["not_covered MultiDoc2Dial min share (module constant)", c["nc_md2d_min_share"]],
            ["max uses of one hold text per split (module constant)", c["max_hold_reuse"]],
            ["identical small-talk exchanges kept per split", c.get("max_small_talk_dup", "")],
            ["filler min chars / max target chars / max docs chars", _limits(c)],
            ["student system sha256", f"`{m['student_system_sha256'][:16]}...`"],
            ["eval version", ev],
        ],
    )
    out += ["", "## Rows by split and variant", ""]
    rows = m["rows"]
    body = [[s, *(rows.get(s, {}).get(v, 0) for v in VARIANTS)] for s in ("train", "dev", "eval")]
    total = [sum(r[i] for r in body) for i in range(1, 4)]
    body.append(["**all**", *total])
    out += _table(["split", *VARIANTS], body)
    n_all = sum(total)
    out += [
        "",
        "Shares over all splits: "
        + ", ".join(f"{v} {_pct(n, n_all)}" for v, n in zip(VARIANTS, total, strict=True))
        + ".",
        "",
    ]
    out += ["Files:", ""]
    out += _table(
        ["file", "rows", "by variant", "sha256"],
        [
            [f"`{k}`", f["rows"], f["by_variant"], f"`{f['sha256'][:12]}`"]
            for k, f in sorted(m["files"].items())
        ],
    )
    out += _domain_section(m)
    out += _drops_section(m)
    out += _mix_section(m)
    out += _hold_section(m)
    out += _cite_section(m)
    out += _share_section(m)
    out += ["", "## Examples", ""]
    out += [
        f"Up to {examples} seeded picks per variant (seed {EXAMPLE_SEED}) from the train SFT "
        "rows (dev and eval rows when train has none). Shown as trained: the last user message "
        "(documents block + customer text) and the target; the system message is the shared "
        "student prompt (spec 2.6) and earlier turns are left out here.",
        "",
    ]
    for v in VARIANTS:
        picks = _examples(train, v, examples) or _examples([*dev, *items], v, examples)
        out += [f"### {v} ({len(picks)})", ""]
        if not picks:
            out += ["No rows.", ""]
        for r in picks:
            out += [*_example(r, m.get("hold_sources", {})), ""]
    out += _gap_section(m)
    out += _open_items(m)
    return "\n".join(out).rstrip() + "\n"


def _limits(c: Mapping[str, Any]) -> str:
    return f"{c['filler_min_chars']} / {c['max_target_chars']} / {c['max_docs_chars']}"


def _domain_section(m: Mapping[str, Any]) -> list[str]:
    out = ["", "## Domain x variant", ""]
    out += [
        "Domain = MultiDoc2Dial domain of the conversation (`dmv`, `ssa`, `studentaid`, `va`) "
        "or `abcd`. ABCD-native `not_covered` rows show MultiDoc2Dial chunks retrieved for a "
        "retail message: **assumed irrelevant** (government docs vs a retail question), not "
        "labelled.",
        "",
    ]
    dv: dict[str, dict[str, int]] = {}
    for per in m["domain_variant"].values():
        for d, vs in per.items():
            for v, n in vs.items():
                dv.setdefault(d, {}).setdefault(v, 0)
                dv[d][v] += n
    out += _table(
        ["domain (all splits)", *VARIANTS],
        [[d, *(dv[d].get(v, 0) for v in VARIANTS)] for d in sorted(dv)],
    )
    for split, per in sorted(m["domain_variant"].items()):
        out += ["", f"{split}:", ""]
        out += _table(
            ["domain", *VARIANTS], [[d, *(per[d].get(v, 0) for v in VARIANTS)] for d in sorted(per)]
        )
    return out


def _drops_section(m: Mapping[str, Any]) -> list[str]:
    out = ["", "## Drops by reason", ""]
    out += [
        "Per turn, first failing rule. `md2d.*`: MultiDoc2Dial turns that are no candidate at "
        "all (`no_label`: the label stage did not cover the turn; `label_failed`: sent but no "
        "usable verdict; `history_not_user`: another agent turn comes right before). "
        "`grounded.*` / `not_covered.*`: why a labelled turn is no candidate of that variant "
        "(one turn can count in both). `abcd.*`: ABCD hold / small-talk turns that are no "
        "target under the plain rules (macro, short, hard flag, unscored, low score). "
        "`*.ratio_trim`: candidates left out to keep `grounded.variants`; "
        "`small_talk.duplicate`: identical exchanges over the cap.",
        "",
    ]
    out += _table(["reason", "turns"], sorted(m["drops"].items()))
    return out


def _mix_section(m: Mapping[str, Any]) -> list[str]:
    ov = m["origin_variant"]
    md_nc = _sum_split({s: per.get("md2d", {}) for s, per in ov.items()}, "not_covered")
    ab_nc = _sum_split({s: per.get("abcd", {}) for s, per in ov.items()}, "not_covered")
    md_st = _sum_split({s: per.get("md2d", {}) for s, per in ov.items()}, "small_talk")
    ab_st = _sum_split({s: per.get("abcd", {}) for s, per in ov.items()}, "small_talk")
    g = _sum_split(m["rows"], "grounded")
    fill = m["fillers"]
    out = ["", "## Domain-shortcut checks", ""]
    out += _table(
        ["check", "value"],
        [
            [
                "not_covered from MultiDoc2Dial (supports + partial removed)",
                f"{md_nc} ({_pct(md_nc, md_nc + ab_nc)})",
            ],
            [
                "not_covered ABCD-native (assumed-irrelevant MultiDoc2Dial chunks)",
                f"{ab_nc} ({_pct(ab_nc, md_nc + ab_nc)})",
            ],
            [
                "MultiDoc2Dial not_covered with in-domain chunks (labelled irrelevant, from an "
                "article other than every gold / supports / partial one)",
                f"{md_nc - fill.get('not_covered', 0)} "
                f"({_pct(md_nc - fill.get('not_covered', 0), md_nc)})",
            ],
            [
                "MultiDoc2Dial not_covered with cross-domain fillers (no such in-domain chunk)",
                f"{fill.get('not_covered', 0)} ({_pct(fill.get('not_covered', 0), md_nc)})",
            ],
            [
                "grounded rows topped up with cross-domain fillers (< distractors.min labelled "
                "irrelevant)",
                f"{fill.get('grounded', 0)} ({_pct(fill.get('grounded', 0), g)})",
            ],
            [
                "grounded rows whose supports chunk is a gold section the retriever did NOT return",
                f"{m['gold_injected']} ({_pct(m['gold_injected'], g)})",
            ],
            ["small_talk from MultiDoc2Dial / ABCD", f"{md_st} / {ab_st}"],
            [
                "shown chunks containing a literal `[n]` in their content",
                m["chunks_with_bracket_numbers"],
            ],
        ],
    )
    out += ["", "Chunks per row (a count that differs by variant would be a shortcut):", ""]
    cc = m["chunk_counts"]
    ks = sorted({int(k) for per in cc.values() for k in per})
    out += _table(
        ["variant", *(str(k) for k in ks)],
        [[v, *(cc.get(v, {}).get(str(k), 0) for k in ks)] for v in VARIANTS if v in cc],
    )
    return out


def _hold_section(m: Mapping[str, Any]) -> list[str]:
    h = m["hold"]
    out = ["", "## Hold-text reuse (MultiDoc2Dial not_covered targets)", ""]
    out += [
        "Pool: real ABCD agent turns of the same split with hold / check / escalate phrasing, "
        "3-20 words, no question, digits, URL, `[n]`, retail / account nouns or names, and a "
        "target under the plain rules (not a macro, not hard-flagged, scored >= min_score when "
        "scored). Pick: seeded hash of the row id into the sorted distinct texts, next text "
        f"when one is used {m['constants']['max_hold_reuse']} times.",
        "",
        f"Distinct texts in the pool by split: {h['pool_by_split']}. Rows: {h['rows']}; distinct "
        f"texts used: {h['distinct_used']}.",
        "",
    ]
    out += _table(
        ["uses of one text", "texts"], sorted(h["reuse_histogram"].items(), key=lambda t: int(t[0]))
    )
    out += ["", "Most used:", ""]
    out += _table(["text", "uses"], [[f"`{t!r}`", n] for t, n in h["top"]])
    return out


def _cite_section(m: Mapping[str, Any]) -> list[str]:
    c = m.get("cite")
    out = ["", "## Citations (G.5)", ""]
    if not c:
        return [*out, "Not cited (`--no-cite` or no citation judge): grounded targets are plain."]
    out += [
        "Grounded SFT train/dev targets get `[n]` markers from the G.5 citation stage, run after "
        "the final chunk shuffle (every kept row is checked with `cite.assert_matches` against "
        "its `rag_context`). Claude picks which sentence cites which `supports` chunk; code "
        "inserts the markers, so stripping them gives the real reply back. Eval references and "
        "OPSD prompts are not cited. Dropped rows are left out of the files.",
        "",
    ]
    out += _table(
        ["", "value"],
        [
            [
                "judge",
                f"{c.get('backend')} {c.get('model')} (CLI {c.get('cli_version')}), "
                f"spec `{c.get('judge_digest')}`",
            ],
            ["limit / cite_all", f"{c.get('limit')} / {c.get('cite_all')}"],
            [
                "grounded train/dev rows / sent / cited / not sent",
                f"{c.get('items')} / {c.get('sent', 0)} / {c.get('cited', 0)} / "
                f"{c.get('not_sent', 0)}",
            ],
            ["dropped by reason", c.get("dropped") or "none"],
            ["markers per kept row (markers: rows)", c.get("markers_per_row")],
            [
                "sentences cited (kept rows)",
                f"{c.get('sentences_cited', 0)} / {c.get('sentences', 0)} "
                f"({c.get('sentences_cited_share', 0):.1%})",
            ],
            [
                "wall seconds, thinking tokens",
                f"{c.get('wall_seconds')}, {c.get('thinking_tokens')}",
            ],
        ],
    )
    return out


def _share_section(m: Mapping[str, Any]) -> list[str]:
    s = m["grounded_share"]
    status = "ok" if s["ok"] else "UNDER the threshold (a full build refuses; a pilot warns)"
    return [
        "",
        "## min_grounded_share",
        "",
        f"Grounded SFT rows (train + dev) {s['grounded_rows']} / eligible MultiDoc2Dial agent "
        f"turns (train + dev; customer message right before; not small talk) "
        f"{s['eligible_turns']} = **{s['share']:.4f}** vs `min_grounded_share` "
        f"{s['min_grounded_share']}: {status}. Of the eligible turns, "
        f"{s['labelled_eligible_turns']} "
        f"are labelled: grounded rows / labelled eligible turns = "
        f"{_pct(s['grounded_rows'], s['labelled_eligible_turns'])}.",
        "",
        "Reading of spec 3.4 used here (owner decision, no contract change for now): 'a customer "
        "message precedes' means the message directly before the agent turn (only those turns "
        "can become rows), and the share counts train + dev (eval items are not training rows).",
    ]


def _gap_section(m: Mapping[str, Any]) -> list[str]:
    k = m["top_k"]
    g = _sum_split(m["rows"], "grounded")
    gold = f"{m['gold_injected']} of {g} grounded rows ({_pct(m['gold_injected'], g)})"
    return [
        "## Train/serve gap (read before trusting any number here)",
        "",
        f"- **k**: rows show k = {k} retrieved chunks (plus 1-2 distractors on grounded rows); "
        f"production `/search/mop` returns the top {PRODUCTION_TOP_K} chunks of up to 1,024 "
        "tokens each (~20k tokens), and the agentic mode merges per-source sub-agents, so what "
        "the answering model sees in production is unknown (ADR-018 open item).",
        f"- **Layout**: `{m['template']['id']}` is PROVISIONAL (docs in the last user message, "
        "`[n] title` + content, no url or date). OSCAR's real layout is not known; a change "
        "re-renders the rows (raw chunks are kept), never relabels them.",
        f"- **Supports beyond top-k**: {gold} show a gold section the retriever did not return "
        "(kept by owner decision: a grounded row has a supporting chunk by construction). "
        "MultiDoc2Dial BM25 recall@3 is ~0.20; production shows only what retrieval returns, so "
        "the pilot over-represents 'the answer is in the docs'.",
        "- **Retriever**: MultiDoc2Dial BM25 over gov-services sections, not DevHub; chunk "
        "lengths and titles differ from production chunks.",
        "",
    ]


def _open_items(m: Mapping[str, Any]) -> list[str]:
    o = m["doc_overlap"]
    return [
        "## Open items",
        "",
        f"- **doc_id overlap train vs dev/eval** (gold articles of MultiDoc2Dial dialogues per "
        f"split): articles by split {o['docs_by_split']}; dev articles also in train "
        f"{o['dev_docs_also_in_train']} ({_share(o['dev_docs_share_in_train'])}), eval articles "
        f"also in train {o['eval_docs_also_in_train']} "
        f"({_share(o['eval_docs_share_in_train'])}). Splits are by conversation, not by article, "
        "so eval measures new conversations over SEEN documents, not unseen documents.",
        "- **OSCAR `/search/mop` field gap**: production returns only `{title, url, content}`: "
        "no tags, `docId`, domain or dates, so the doc_id dedupe, the access-safety tag rules "
        "and per-domain reporting cannot run on production chunks (Phase 0 decision, owner + "
        "rag team).",
        "- **Labels for dev and eval** (waiting on the owner): G.3 labels train turns only; "
        "MultiDoc2Dial dev/eval turns are skipped (`no_label`), and the per-split mix then "
        "trims dev and eval to the variants that have candidates. The full labelling run "
        "should include dev + eval turns.",
        "- **not_covered chunks** (owner decision): an abstain row shows only chunks labelled "
        "`irrelevant` from an article (doc_id) other than every gold section's and every "
        "supports / partial chunk's (G.3 labels are about the reply, so a same-article chunk "
        "could still answer the question), else cross-domain fillers; customer turns that are "
        "no question or request are not used (`not_covered.nc_not_a_request`).",
        "- **`[n]` inside chunk content**: MultiDoc2Dial sections carry their own link markers "
        "(`[1]`, `[10]`); they only reach the prompt (targets with a literal `[n]` are dropped), "
        "but they can be confused with the `[n]` chunk numbering.",
        "- **Lineage of MultiDoc2Dial not_covered rows** (owner decision): `source` stays "
        "`multidoc2dial` (the prompt), `license` is the SPDX expression `Apache-2.0 AND MIT` "
        "(the target is an ABCD hold turn); the ABCD turn id is in `grounded/manifest.json` "
        "`hold_sources` and in the examples above.",
        "",
    ]


def _share(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def write_report(build_dir: Path, out: Path, **kw: Any) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(build_dir, **kw), encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    p.add_argument("build_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--title", default="Grounded pilot: variants (task G.4)")
    p.add_argument("--note", action="append", default=[])
    a = p.parse_args(argv)
    write_report(a.build_dir, a.out, title=a.title, notes=a.note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
