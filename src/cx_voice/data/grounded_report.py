"""Grounded build report (task G.4): a Markdown report from a build directory.

Reads ``grounded/manifest.json`` and the grounded JSONL files written by the variants stage
(:mod:`cx_voice.data.variants`) and writes a Markdown report: variant counts, drops by reason,
domain x variant, not_covered origin and filler shares, chunk counts per variant, hold-text reuse,
``min_grounded_share``, rendered examples per variant (the student view exactly as trained: the
last user message with its documents block, then the target) and the open items, including the
train/serve gap of the PROVISIONAL prompt layout.

Usage::

    uv run python -m cx_voice.data.grounded_report <build dir> <out.md> \\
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
    ANSWER_IN_CONTEXT_MIN,
    GROUNDED_MANIFEST,
    GROUNDED_SFT_TEST,
    GROUNDED_SFT_TRAIN,
    grounded_eval_path,
)

VARIANTS: Final = ("grounded", "not_covered", "small_talk")
EXAMPLES_PER_VARIANT: Final = 20
EXAMPLE_SEED: Final = 1
MAX_EXAMPLE_CHARS: Final = 4000
"""An example's user message longer than this is cut in the REPORT only (marked)."""
PRODUCTION_TOP_K: Final = 20


def _fo(m: Mapping[str, Any], which: str) -> str:
    fo = (m.get("converted") or {}).get("filler_only") or {}
    n, d = fo.get(f"{which}_filler_rows", 0), fo.get(f"{which}_rows", 0)
    return f"{n} ({_pct(n, d)})"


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
        extra += f"; target = filler hold turn `{hold}`; license `{row.license}`"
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
    title: str = "Grounded build: variants (task G.4)",
    notes: Sequence[str] = (),
    examples: int = EXAMPLES_PER_VARIANT,
) -> str:
    m = json.loads((build_dir / GROUNDED_MANIFEST).read_text("utf-8"))
    ev = int(m["eval_version"])
    train = _read_rows(build_dir / GROUNDED_SFT_TRAIN, SFTRow)
    test = _read_rows(build_dir / GROUNDED_SFT_TEST, SFTRow)
    items = _read_rows(build_dir / grounded_eval_path(ev), EvalItem)
    t = m["template"]
    c = m["constants"]
    out: list[str] = [f"# {title}", ""]
    out += [
        "Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is the real "
        "human agent text, unchanged byte for byte, except that a grounded target gets one "
        "appended mined closing line with `{{link:n}}` for its main supporting chunk; Claude "
        "only labelled chunks (G.3). Targets carry no citation markers. A URL in the real reply "
        "is mapped to `{{link:n}}` when it matches a shown supporting chunk, otherwise the row is "
        "dropped (ADR-018 amendment 5, G.5).",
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
            [
                "max OPSD row chars (teacher_prompt + other message contents; OPSD only)",
                c.get("max_opsd_chars", "n/a"),
            ],
            ["student system sha256", f"`{m['student_system_sha256'][:16]}...`"],
            ["eval version", ev],
        ],
    )
    out += ["", "## Rows by split and variant", ""]
    rows = m["rows"]
    body = [[s, *(rows.get(s, {}).get(v, 0) for v in VARIANTS)] for s in ("train", "test", "eval")]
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
    if m.get("skipped_files"):
        out += ["", f"Not written (full build, empty): {m['skipped_files']}."]
    out += _planned_section(m)
    out += _supply_section(m)
    out += _domain_section(m)
    out += _drops_section(m)
    out += _mix_section(m)
    out += _hold_section(m)
    out += _links_section(m)
    out += _share_section(m)
    out += ["", "## Examples", ""]
    out += [
        f"Up to {examples} seeded picks per variant (seed {EXAMPLE_SEED}) from the train SFT "
        "rows (test and eval rows when train has none). Shown as trained: the last user message "
        "(documents block + customer text) and the target; the system message is the shared "
        "student prompt (spec 2.6) and earlier turns are left out here.",
        "",
    ]
    for v in VARIANTS:
        picks = _examples(train, v, examples) or _examples([*test, *items], v, examples)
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
        "or the filler source. Filler-native `not_covered` rows show MultiDoc2Dial chunks "
        "retrieved for a filler message: **assumed irrelevant** (government docs vs another "
        "source's question), not labelled.",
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
        "(one turn can count in both). `filler.*`: filler hold / small-talk turns that are no "
        "target under the plain rules (macro, short, hard flag, unscored, low score). "
        "`*.ratio_trim`: surplus not_covered / small-talk candidates over their target "
        "(grounded is trimmed only by option (a) conversion); `small_talk.duplicate`: "
        "identical exchanges over the cap; "
        "`*.opsd_too_long`: OPSD prompt rows over the OPSD length guard (the SFT row stays).",
        "",
    ]
    out += _table(["reason", "turns"], sorted(m["drops"].items()))
    cf = m.get("chunk_filters") or {}
    if cf:
        out += [
            "",
            "Chunks taken out of rows that are still built (not drops): irrelevant chunks of an "
            "article that holds a gold / supports / partial section; `dup_text.*`: chunks with the "
            "same (casefolded, whitespace-collapsed) text as a shown chunk, dropped in assembly "
            "(`label_disagreements`: copies with different labels, the stronger is used).",
            "",
        ]
        out += _table(["filter", "count"], sorted(cf.items()))
    return out


def _planned_section(m: Mapping[str, Any]) -> list[str]:
    out = ["", "## Planned vs realised", ""]
    out += [
        "ADR-018 amendments 1 and 2: `grounded.variants` are targets relative to grounded "
        "rows: target(v) = round(w_v / w_grounded x grounded rows); small talk gets "
        "min(target, available). not_covered is at least 70% MultiDoc2Dial; when the "
        "MultiDoc2Dial turns that cannot be grounded are too few, grounded-eligible turns are "
        "converted (option (a), owner decision 2026-12-10: supports and partial chunks removed, "
        "filler hold target), the fewest that meet the target; grounded is trimmed only by them "
        "(`converted`: minus on grounded, plus on not_covered). `planned` = selected by the mix; "
        "`realised` = rows written (after hold-text and filler retrieval drops).",
        "",
    ]
    rows = []
    for split, per in sorted((m.get("mix") or {}).items()):
        for v in VARIANTS:
            r = per[v]
            rows.append(
                [
                    split,
                    v,
                    r["available"],
                    r["target"],
                    r["planned"],
                    r["realised"],
                    _share(r["planned_share"]),
                    _share(r["realised_share"]),
                    r.get("converted", 0),
                    r["shortfall"],
                ]
            )
    out += _table(
        [
            "split",
            "variant",
            "available",
            "target",
            "planned",
            "realised",
            "planned share",
            "realised share",
            "converted",
            "shortfall",
        ],
        rows,
    )
    conv = m.get("converted") or {}
    if conv:
        planned = conv.get("planned_by_split_domain") or {}
        written = conv.get("rows_by_split_domain") or {}
        out += [
            "",
            f"Converted grounded-eligible turns (option (a)): {conv.get('planned', 0)} planned, "
            f"{conv.get('rows', 0)} written as not_covered rows; convertible turns (a not_covered "
            f"twin exists) by split: {conv.get('convertible_by_split')}. By domain (spread in "
            "proportion to grounded supply):",
            "",
        ]
        keys = sorted({(s, d) for s, per in planned.items() for d in per})
        out += _table(
            ["split", "domain", "converted (planned)", "converted (rows)"],
            [[s, d, planned[s][d], (written.get(s) or {}).get(d, 0)] for s, d in keys],
        )
        out += [
            "",
            "Convertible turns left out because earlier agent turns already cover at least "
            f"{ANSWER_IN_CONTEXT_MIN:.0%} of the real reply's content words: "
            f"{conv.get('answer_in_context_excluded') or {}}. Within a domain, turns that keep a "
            "same-domain irrelevant chunk are converted first.",
        ]
    return out


def _supply_section(m: Mapping[str, Any]) -> list[str]:
    sup = m.get("small_talk_supply") or {}
    out = ["", "## Small-talk supply", ""]
    out += [
        "Small-talk candidates (customer greeting / thanks / closing answered by an agent "
        "greeting / thanks / closing), all MultiDoc2Dial and filler conversations (no labels "
        "needed), by duplicate cap (identical exchanges kept per split), with and without the "
        "filler agent turns that de-macro flags as macros. Macro-flagged greetings and thanks are "
        "allowed as small-talk targets only (ADR-018 amendment 1). Chosen cap: "
        f"**{sup.get('chosen_cap', m['constants'].get('max_small_talk_dup'))}**.",
        "",
    ]
    by = sup.get("by_split") or {}
    caps = sorted(
        {int(k[3:]) for per in by.values() for k in per if k.startswith("cap") and k[3:].isdigit()}
    )
    head = ["split", "raw", "raw, no macro"]
    for k in caps:
        head += [f"cap {k}", f"cap {k}, no macro"]
    body = []
    for split, per in sorted(by.items()):
        row = [split, per.get("raw", 0), per.get("raw_no_macro", 0)]
        for k in caps:
            row += [per.get(f"cap{k}", 0), per.get(f"cap{k}_no_macro", 0)]
        body.append(row)
    out += _table(head, body)
    mc = sup.get("macro_candidates") or {}
    out += [
        "",
        "Filler small-talk candidates whose target is macro-flagged (lost to "
        f"`filler.macro_target` before amendment 1), by split and origin: {mc or 'none'}.",
    ]
    return out


def _mix_section(m: Mapping[str, Any]) -> list[str]:
    ov = m["origin_variant"]
    md_nc = _sum_split({s: per.get("md2d", {}) for s, per in ov.items()}, "not_covered")
    fill_nc = _sum_split({s: per.get("filler", {}) for s, per in ov.items()}, "not_covered")
    md_st = _sum_split({s: per.get("md2d", {}) for s, per in ov.items()}, "small_talk")
    fill_st = _sum_split({s: per.get("filler", {}) for s, per in ov.items()}, "small_talk")
    g = _sum_split(m["rows"], "grounded")
    fill = m["fillers"]
    out = ["", "## Domain-shortcut checks", ""]
    out += _table(
        ["check", "value"],
        [
            [
                "not_covered from MultiDoc2Dial (supports + partial removed)",
                f"{md_nc} ({_pct(md_nc, md_nc + fill_nc)})",
            ],
            [
                "not_covered filler-native (assumed-irrelevant MultiDoc2Dial chunks)",
                f"{fill_nc} ({_pct(fill_nc, md_nc + fill_nc)})",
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
                "converted rows with cross-domain fillers only (compare with grounded below)",
                _fo(m, "converted"),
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
            ["small_talk from MultiDoc2Dial / filler", f"{md_st} / {fill_st}"],
            [
                "shown chunks containing a bracketed number (MultiDoc2Dial span-id artifact)",
                m.get("chunks_with_bracket_numbers", "n/a"),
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
        "Pool: real filler agent turns of the same split with hold / check / escalate phrasing, "
        "3-20 words, no question, digits, URL, retail / account nouns or names, and a "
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


def _links_section(m: Mapping[str, Any]) -> list[str]:
    u = m.get("urls") or {}
    lk = m.get("links") or {}
    sp = m.get("supports_per_grounded_row") or {}
    out = ["", "## Links and supporting chunks (ADR-018 amendment 5)", ""]
    out += [
        "No citation markers and no raw URLs in targets: the model links a linkable chunk (a url, "
        "or a MultiDoc2Dial page) with `{{link:n}}`, rendered to the url at serving. Target "
        "building (G.5): a URL of the real reply that matches a shown supporting chunk becomes "
        "`{{link:n}}`, any other URL drops the row, and a reply with no link gets one mined "
        "closing line when its main supporting chunk is linkable. The prompt never "
        'shows a url, only `link="yes"` on linkable documents. A reply with a bracketed number '
        "such as `[25]` (a MultiDoc2Dial span-id "
        "artifact) is dropped (`grounded.bracket_marker`), so the model does not learn to write "
        "citation-like markers.",
        "",
    ]
    out += _table(
        ["", "value"],
        [
            ["chunks shown (summed over rows)", u.get("chunks_shown", "n/a")],
            ["of which with a url", u.get("chunks_with_url", "n/a")],
            ["of which linkable", u.get("chunks_linkable", "n/a")],
            ["of which not linkable", u.get("chunks_not_linkable", "n/a")],
            ["chunks by link source", u.get("chunks_by_link_source") or "n/a"],
            ["targets with a URL, by variant", u.get("targets_with_url") or "none"],
            ["URLs mapped to `{{link:n}}` (rule 1)", lk.get("mapped", "n/a")],
            ["closing lines appended (rule 3)", lk.get("appended", "n/a")],
            ["appended, by phrase", lk.get("appended_by_phrase") or "none"],
            ["rows whose main chunk is not linkable", lk.get("main_not_linkable", "n/a")],
            *[[f"rows dropped: `{r}`", n] for r, n in (lk.get("drops") or {}).items()],
            [
                "grounded rows by supporting chunks shown (split: {n: rows})",
                sp or "n/a",
            ],
        ],
    )
    return out


def _share_section(m: Mapping[str, Any]) -> list[str]:
    s = m["grounded_share"]
    status = "ok" if s["ok"] else "UNDER the threshold (a full build refuses; a pilot warns)"
    splits = " + ".join(s.get("splits") or ["train"])
    proj = s.get("projected_share")
    return [
        "",
        "## min_grounded_share",
        "",
        f"Measured on supply (ADR-018 amendment 1, spec 3.4) over the labelled splits among "
        f"train and test ({splits}; label splits {s.get('label_splits')}), re-checked after "
        f"option (a): grounded candidates {s.get('grounded_supply_before_conversion')} minus "
        f"converted = {s['grounded_supply']} / eligible MultiDoc2Dial agent turns "
        f"{s['eligible_turns']} = "
        f"**{s['share']:.4f}** vs `min_grounded_share` {s['min_grounded_share']}: {status}.",
        "",
        f"Projected for a full label run (grounded candidates / LABELLED eligible turns "
        f"{s['labelled_eligible_turns']}): **{'n/a' if proj is None else f'{proj:.4f}'}**. "
        f"Grounded rows written: {s['grounded_rows']}. Eligible "
        f"turns by split: {s.get('eligible_by_split')}; labelled: "
        f"{s.get('labelled_eligible_by_split')}.",
        "",
        "Reading of spec 3.4 (owner decision): 'a customer message precedes' means the message "
        "directly before the agent turn (only those turns can become rows); eval items are not "
        "training rows; test counts only once it is labelled (`--label-splits`).",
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
        "one `<document>` per chunk: title, url when present, content; no number or date). "
        "OSCAR's real layout is not known; a change "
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
        f"- **doc_id overlap train vs test/eval** (gold articles of MultiDoc2Dial dialogues per "
        f"split): articles by split {o['docs_by_split']}; test articles also in train "
        f"{o['test_docs_also_in_train']} ({_share(o['test_docs_share_in_train'])}), eval articles "
        f"also in train {o['eval_docs_also_in_train']} "
        f"({_share(o['eval_docs_share_in_train'])}). Splits are by conversation, not by article, "
        "so eval measures new conversations over SEEN documents, not unseen documents.",
        "- **OSCAR `/search/mop` field gap**: production returns only `{title, url, content}`: "
        "no tags, `docId`, domain or dates, so the doc_id dedupe, the access-safety tag rules "
        "and per-domain reporting cannot run on production chunks (Phase 0 decision, owner + "
        "rag team).",
        "- **Labels for test and eval** (waiting on the owner): `--label-splits` (default "
        "`train`) is the code path; this sample labels train only, so MultiDoc2Dial test/eval "
        "turns are skipped (`no_label`) and a full build without eval labels skips (never "
        "freezes) an empty grounded eval file.",
        "- **not_covered chunks** (owner decision): an abstain row shows only chunks labelled "
        "`irrelevant` from an article (doc_id) other than every gold section's and every "
        "supports / partial chunk's (G.3 labels are about the reply, so a same-article chunk "
        "could still answer the question), else cross-domain fillers; customer turns that are "
        "no question or request are not used (`not_covered.nc_not_a_request`).",
        "- **Links in the pilot**: MultiDoc2Dial chunks have no url but are linkable (real "
        "public pages, ADR-018 amendment 5), so grounded targets carry `{{link:n}}` (G.5); "
        "offline they cannot be rendered to a real URL (`link_no_url`). "
        "A raw URL the model writes fails the eval hard limit `raw_url`; a malformed, unresolved "
        "or not-linkable placeholder fails `bad_link`.",
        "- **Lineage of MultiDoc2Dial not_covered rows** (owner decision): `source` stays "
        "`multidoc2dial` (the prompt), `license` is the SPDX expression of both licences "
        "(the target is a filler hold turn); its turn id is in `grounded/manifest.json` "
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
    p.add_argument("--title", default="Grounded build: variants (task G.4)")
    p.add_argument("--note", action="append", default=[])
    a = p.parse_args(argv)
    write_report(a.build_dir, a.out, title=a.title, notes=a.note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
