"""Render ``reports/data/grounded-pilot.md`` (tasks G.4, refreshed in G.9) from a grounded build.

CPU only. Reads the build directory (``grounded/manifest.json``, ``grounded/sft/*.jsonl``, the
retrieve stage meta for the re-split) and the metrics of the MLflow build run (label stage counts:
the build used the label store, so no label report file exists). It never calls a judge, the
retriever, the Hub or a score store.

Usage::

    uv run python reports/data/make_grounded_pilot_report.py <build dir containing grounded/> \\
        <build run id> reports/data/grounded-pilot.md --sha <main sha> [--env-file <.env>]
        [--log-mlflow --pr N]  # also log the refresh as an MLflow run (tags, artifacts, numbers)
"""

# ruff: noqa: E501  (report prose and tables are long lines on purpose)

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cx_voice.common.env import load_settings
from cx_voice.common.schemas import SFTRow
from cx_voice.common.tracking import Tracker
from cx_voice.data import grounded_report as gr
from cx_voice.data.variants import GROUNDED_MANIFEST, GROUNDED_SFT_TRAIN

DOC_CHUNK_CHARS = 600
"""A document chunk longer than this is cut in the report only (marked)."""
QUESTION_CHARS = 700
SPLIT_NAMES = {"train": "train", "dev": "test (`dev` today)", "eval": "eval"}
ABCD_SCORED = 55
"""ABCD eval items with a stored v1 verdict as of 2026-12-11 (owner statement; no store is read)."""
TASK = "G.9"
SESSION = "rag-grounded-voice-train"


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()} [... {len(text) - limit} chars cut in this report only]"


def _shorten_last(last: str) -> str:
    """Cut each document chunk and the customer message separately: the question stays whole."""
    head, sep, question = last.partition("</documents>")
    if not sep:
        return _cut(last, 2 * DOC_CHUNK_CHARS)
    parts = head.split("\n\n")
    return (
        "\n\n".join(_cut(p, DOC_CHUNK_CHARS) for p in parts) + sep + _cut(question, QUESTION_CHARS)
    )


def duplicate_text_rows(rows: Sequence[SFTRow]) -> Counter[str]:
    """Rows (by variant) that show at least two chunks with identical text (after dedup: none)."""
    out: Counter[str] = Counter()
    for r in rows:
        texts = [c.content for c in r.rag_context or []]
        if len(set(texts)) < len(texts):
            out[r.variant or ""] += 1
    return out


def _example(row: SFTRow, hold: Mapping[str, str]) -> list[str]:
    last = _shorten_last(row.messages[-2].content)
    tag = ""
    if row.variant == "not_covered":
        tag = (
            "; MultiDoc2Dial prompt, ABCD hold target"
            if row.source == "multidoc2dial"
            else "; ABCD-native"
        )
    if row.id in hold:
        tag += f"; target = ABCD hold turn `{hold[row.id]}`"
    earlier = sum(1 for m in row.messages[:-2] if m.role in ("user", "assistant"))
    n_ch = len(row.rag_context or [])
    head = (
        f"**`{row.id}`** ({row.variant}; {n_ch} chunk{'' if n_ch == 1 else 's'}; "
        f"{earlier} earlier turn{'' if earlier == 1 else 's'} not shown{tag})"
    )
    return [
        head,
        "",
        "Last user message:",
        "",
        *gr._fence(last),
        "",
        "Target:",
        "",
        *gr._fence(row.messages[-1].content),
    ]


def _examples_section(rows: Sequence[SFTRow], m: Mapping[str, Any]) -> list[str]:
    out = ["", "## 20 rendered examples per variant", ""]
    out += [
        "Seeded random picks from `sft/train.jsonl` (seed `grounded_report.EXAMPLE_SEED`, per "
        "variant), shown as trained: the last user message (documents block, then the customer "
        "text) and the target. Earlier turns are not shown. Each document chunk is cut at "
        f"{DOC_CHUNK_CHARS} characters and the customer text at {QUESTION_CHARS} in this report "
        "only (cuts are marked). The layout is `provisional-last-user-v2`: no url and no citation "
        'marker is shown, a linkable chunk is marked `link="yes"`; a grounded target ends with '
        "one closing line holding `{{link:n}}`.",
        "",
        f"Chunk text can contain its own `[n]` marks ({m['chunks_with_bracket_numbers']:,} shown "
        "chunks); these are span-id artifacts of the source, not citations.",
    ]
    for variant in gr.VARIANTS:
        out += ["", f"### {variant}", ""]
        for i, row in enumerate(gr._examples(list(rows), variant, 20), 1):
            assert isinstance(row, SFTRow)
            out += [f"Example {i}.", "", *_example(row, m["hold_sources"]), ""]
    return out


def _split_section(m: Mapping[str, Any], meta: Mapping[str, Any]) -> list[str]:
    rep = meta["report"]
    moved = {tuple(k): n for k, n in rep["resplit_moved"]["__counter__"]}
    unused = dict(rep["resplit_unused"]["__counter__"])
    convs = dict(rep["conversations"]["__counter__"])
    rows = m["rows"]
    out = ["", "## Splits: option C re-split (ADR-018 amendment 4)", ""]
    out += [
        "Owner decision 2026-12-10. A seeded 5% + 5% of whole, already-labelled train "
        "conversations (per domain, seed 42, config `data.grounded.resplit`) became the test and eval "
        "splits; MultiDoc2Dial's own dev and eval conversations are not used. Files and "
        "manifest keys keep the current names. Planned rename (owner, revised): `dev` becomes "
        "`test`, `train` and `eval` keep their names; the renaming code lands in a later PR.",
        "",
    ]
    out += gr._table(
        ["split", "conversations", *gr.VARIANTS, "all rows"],
        [
            [
                SPLIT_NAMES[s],
                f"{convs.get(s, 0):,}",
                *(f"{rows[s][v]:,}" for v in gr.VARIANTS),
                f"{sum(rows[s].values()):,}",
            ]
            for s in ("train", "dev", "eval")
        ],
    )
    out += [
        "",
        "The `eval` rows are the frozen eval items (`answer` = grounded, `abstain` = not_covered).",
        "",
    ]
    out += gr._table(
        ["domain", "moved to test (`dev` today)", "moved to eval"],
        [
            [d, moved.get((d, "dev"), 0), moved.get((d, "eval"), 0)]
            for d in sorted({k[0] for k in moved})
        ],
    )
    out += [
        "",
        f"Corpus conversations left unused (original split): dev {unused.get('dev', 0)}, eval "
        f"{unused.get('eval', 0)}. Every test and eval article is also in train "
        f"({m['doc_overlap']['dev_docs_also_in_train']}/{m['doc_overlap']['docs_by_split']['dev']} "
        f"test, {m['doc_overlap']['eval_docs_also_in_train']}/"
        f"{m['doc_overlap']['docs_by_split']['eval']} eval): the splits measure new conversations "
        "over seen documents, not unseen documents (accepted in amendment 4).",
    ]
    return out


def _labelling_section(rm: Mapping[str, float], m: Mapping[str, Any]) -> list[str]:
    g = {k: int(rm[f"label.gold.{k}"]) for k in ("supports", "partial", "irrelevant")}
    h = {k: int(rm[f"label.retrieved_only.{k}"]) for k in g}
    a = {k: int(rm[f"label.chunk.{k}"]) for k in g}
    out = ["", "## Labelling (G.3, read from the label store)", ""]
    out += [
        "This build sent no label call (`--label-cache-only`, MLflow `label.calls` "
        f"{rm['label.calls']:.0f}): all {rm['label.store_hits']:,.0f} pool turns "
        f"(train {rm['retrieve.turns.split.train']:,.0f}, test "
        f"{rm['retrieve.turns.split.dev']:,.0f}, eval {rm['retrieve.turns.split.eval']:,.0f}) were "
        "read from the verdict store written by the G.3 run (judge digest `e16652f726ba8e14`, "
        f"claude-opus-5-5). Labelled {rm['label.labelled']:,.0f}, inconsistent (no usable "
        f"verdict) {rm['label.failed']:.0f}. Turns with factual claims "
        f"{rm['label.has_factual_claims']:,.0f}; turns with all claims supported "
        f"{rm['label.all_claims_supported']:,.0f} (includes turns with no factual claims).",
        "",
        "Chunk labels (one label per chunk shown to the judge):",
        "",
    ]
    out += gr._table(
        ["chunk kind", *g, "total"],
        [
            ["gold (MultiDoc2Dial reference sections)", *g.values(), sum(g.values())],
            ["retrieved only", *h.values(), sum(h.values())],
            ["all", *a.values(), sum(a.values())],
        ],
    )
    gs = m["grounded_share"]
    out += [
        "",
        f"`min_grounded_share`: {gs['share']:.3f} against the minimum {gs['min_grounded_share']} "
        f"(ok: {gs['ok']}; {gs['grounded_supply']:,} grounded supply over "
        f"{gs['eligible_turns']:,} eligible turns, train + test).",
    ]
    return out


def _variants_section(m: Mapping[str, Any]) -> list[str]:
    cv = m["converted"]
    out = ["", "## Variant counts by split", ""]
    keys = ("available", "target", "planned", "realised", "converted", "shortfall")
    out += gr._table(
        ["split", "variant", *keys],
        [
            [SPLIT_NAMES[s], v, *(m["mix"][s][v][k] for k in keys)]
            for s in ("train", "dev", "eval")
            for v in gr.VARIANTS
        ],
    )
    tr = m["mix"]["train"]
    out += [
        "",
        f"Option (a) (ADR-018 amendment 2): {cv['rows']:,} grounded-eligible turns are converted "
        "to not_covered (their target is an ABCD hold turn; supports and partial chunks are "
        "removed), the fewest that meet the not_covered target, in proportion to grounded supply "
        "by domain. Rows by split and domain: "
        + "; ".join(
            f"{SPLIT_NAMES[s]} " + ", ".join(f"{d} {n}" for d, n in sorted(per.items()))
            for s, per in cv["rows_by_split_domain"].items()
        )
        + f". Answer-in-context exclusions: {cv['answer_in_context_excluded']}.",
        "",
        f"Small talk binds in train: {tr['small_talk']['available']:,} available against a "
        f"{tr['small_talk']['target']:,} target (shortfall {tr['small_talk']['shortfall']:,}), "
        f"after the {m['constants']['max_small_talk_dup']}-per-identical-exchange cap. not_covered "
        f"train: {tr['not_covered']['planned']:,} planned, {tr['not_covered']['realised']:,} "
        f"realised (the gap is `not_covered.abcd_no_retrieval`, "
        f"{m['drops'].get('not_covered.abcd_no_retrieval', 0)}).",
        "",
        "Files (sha256 prefix): "
        + "; ".join(
            f"`{k}` {f['rows']:,} rows `{f['sha256'][:12]}`" for k, f in sorted(m["files"].items())
        )
        + ".",
    ]
    return out


def _dedup_section(m: Mapping[str, Any], dup: Mapping[str, Counter[str]]) -> list[str]:
    cf = m["chunk_filters"]
    shown = {
        s: sum(c.values()) for s, c in dup.items()
    }  # rows (any variant) still showing duplicate text
    return [
        "",
        "## Duplicate chunk text removed (PR #47)",
        "",
        "Row assembly drops a shown chunk whose casefolded, whitespace-collapsed text matches one "
        "already chosen (`variants.dedup_labels`; copies of a section under sibling doc_ids). It "
        "runs after labelling, so no label was re-requested. Before the fix the pilot train file "
        "had 1,294 grounded and 497 not_covered rows showing duplicate text.",
        "",
        f"- Chunks dropped: {cf['dup_text.chunks']:,} over {cf['dup_text.turns']:,} turns; "
        f"copies with different labels (the stronger label is used): "
        f"{cf['dup_text.label_disagreements']}.",
        f"- Not_covered chunks from the gold article taken out: "
        f"{cf['not_covered.irrelevant_same_doc.chunks']:,} over "
        f"{cf['not_covered.irrelevant_same_doc.turns']:,} turns (irrelevant-labelled chunks of an "
        "article that also holds a supports, partial or gold section).",
        f"- Measured on the written train and test (`dev`) files: rows still showing identical chunk "
        f"text, train {shown.get('train', 0)}, test {shown.get('dev', 0)}.",
    ]


def _links_section(m: Mapping[str, Any]) -> list[str]:
    lk, u = m["links"], m["urls"]
    out = ["", "## `{{link:n}}` targets (G.5, ADR-018 amendment 5)", ""]
    out += [
        "A target never holds a raw URL or a citation marker. The model links a linkable chunk "
        "(a url, or a MultiDoc2Dial page) with `{{link:n}}`, rendered to the url at serving. "
        "Target rules: a URL of the real reply that matches a shown supporting chunk becomes "
        "`{{link:n}}` (rule 1), any other URL drops the row (`url_not_in_context`), and a reply "
        "with no link gets one mined closing line when its main supporting chunk is linkable "
        '(rule 3). The prompt shows `link="yes"`, never a url. A reply with a bracketed number '
        "such as `[25]` is dropped (`grounded.bracket_marker`).",
        "",
    ]
    out += gr._table(
        ["", "value"],
        [
            ["chunks shown (summed over rows)", f"{u['chunks_shown']:,}"],
            ["of which with a url", u["chunks_with_url"]],
            ["of which linkable", f"{lk['chunks_linkable']:,}"],
            ["of which not linkable", lk["chunks_not_linkable"]],
            ["rule 1: URLs mapped to `{{link:n}}`", lk["mapped"]],
            ["rule 3: closing lines appended", f"{lk['appended']:,} (every kept grounded row)"],
            [
                "appended, by split",
                ", ".join(f"{SPLIT_NAMES[s]} {v['appended']:,}" for s, v in lk["by_split"].items()),
            ],
            ["append skipped (too long)", lk["append_skipped_too_long"]],
            ["rows whose main chunk is not linkable", lk["main_not_linkable"]],
            *[[f"rows dropped: `{r}`", n] for r, n in lk["drops"].items()],
            ["phrase list sha256", f"`{lk['phrases_sha256'][:16]}...`"],
        ],
    )
    out += [
        "",
        "The 9 final phrases (owner kept the mined list as final, G.5), rows per phrase:",
        "",
    ]
    out += gr._table(
        ["phrase", "rows"],
        [[f"`{p}`", lk["appended_by_phrase"][p]] for p in lk["phrases"]],
    )
    out += [
        "",
        "MultiDoc2Dial has no urls, so rule 1 never fires and every kept row gets a closing line: "
        "the closing line is not a learned decision to link, and offline a placeholder cannot be "
        "rendered to a real url (`link_no_url`). The 98 dropped rows are replies that wrote a URL.",
    ]
    return out


def _supports_section(m: Mapping[str, Any]) -> list[str]:
    sp = m["supports_per_grounded_row"]
    ks = sorted({k for per in sp.values() for k in per})
    return [
        "",
        "## Supporting chunks per grounded row (after dedup)",
        "",
        *gr._table(
            ["split", *(f"{k} supporting" for k in ks)],
            [
                [SPLIT_NAMES[s], *(f"{sp[s].get(k, 0):,}" for k in ks)]
                for s in ("train", "dev", "eval")
            ],
        ),
        "",
        f"Gold sections the retriever did not return but the row shows anyway: "
        f"{m['gold_injected']:,} of {m['links']['grounded_rows']:,} grounded rows "
        f"({m['gold_injected'] / m['links']['grounded_rows']:.1%}); MultiDoc2Dial BM25 recall@3 "
        "is about 0.20.",
    ]


def _eval_section(m: Mapping[str, Any]) -> list[str]:
    f = m["files"][f"grounded/eval/eval-grounded-v{m['eval_version']}.jsonl"]
    abcd = f["by_source"]["abcd"]
    return [
        "",
        f"## Eval of record candidate: `eval-grounded-v{m['eval_version']}` (frozen, provisional)",
        "",
        f"- {f['rows']:,} items ({f['by_variant']}), sha256 `{f['sha256']}`, template "
        f"`{m['template']['id']}` (sha256 `{m['template']['sha256'][:16]}...`). Frozen locally "
        "like v1: later builds keep these bytes (only `retrieval.called_at` is ignored).",
        f"- **Unscored.** The build ran with `--no-score` (manifest `scored: {str(m['scored']).lower()}`). "
        f"The {abcd} ABCD items (46 abstain, 237 small_talk) have no quality score: "
        f"{ABCD_SCORED} of {abcd} have a v1 verdict stored as of 2026-12-11; the rest await the "
        "resumed v1 scoring. The MultiDoc2Dial items are labelled, not scored.",
        "- **Not Hub-freeze-checked.** The Hub freeze check does not cover grounded files and the "
        "build directory does not tell a scored from an unscored eval (open item: grounded "
        "publish). The eval of record must be chosen by hand until then. Nothing is published "
        "and no dataset tag is pushed.",
    ]


RISKS = """
## Risks and open items

- **Train/serve gap.** The harness calls `/search/mop`, which returns about 20 chunks (up to
  1,024 tokens each), while training uses `top_k` 3 plus 1-2 distractors; a 20-chunk prompt does
  not fit `max_length` (3072 SFT, 4096 OPSD). @INJ@ of @NG@ grounded rows (@INJP@) show a gold
  section the retriever did not return, so the pilot over-represents "the answer is in the docs".
- **Always-link shortcut.** Every kept grounded row ends with a closing `{{link:n}}` line
  (rule 3), and no abstain or small-talk target has one. The model can learn "grounded means
  link". Watch `link_present_rate`, `link_absent_rate` and `links_not_allowed_rate` in eval.
- **No real urls offline.** MultiDoc2Dial has no urls (0 of @CS@ shown chunks), so placeholders
  are never rendered here; the OSCAR `oscar_rag` chunks carry urls (some empty) and are needed
  to test rendering.
- **The prompt layout is provisional** (`provisional-last-user-v2`). A model is only valid with
  the template sha256 it was trained on.
- **Splits share documents.** Every test and eval article is also in train (see Splits).
- **`/search/mop` is missing fields** (`{title, url, content}` only: no tags, `docId`, domain or
  dates). This is the Phase 0 item.
- **`cxv train run` (2.1) is a stub.** It must inject the `grounded/...` files and run a
  teacher-view pre-flight token check.
- **Unscored ABCD rows.** The ABCD `small_talk` / `not_covered` rows of all three splits are not
  filtered by `min_score`; the scored rebuild writes a different directory.
- **Small-talk shortfall and domain cue.** @STR@ realised against a @STT@ target (shortfall
  @STS@), and @STA@ of @STR@ small-talk rows are ABCD, so the model can learn "retail message
  means small talk or hold". Watch abstention accuracy by domain in eval.
- **The eval hedged-answer classifier is rule-based**; hand-audited precision is about 70-80%
  (G.7), so `hedged_answer_rate` is indicative.
- **L2 judge scores before G.10 are not comparable** (rubric sha256 `21479a4b...` to
  `901339a8...`); the compare smoke report has no L2 section for that reason.
- **Token lengths and time estimates are stale.** They were measured on the v0/v1 template and
  the pre-dedup pool (`docs/runbooks/grounded-training.md`); re-measure on this build before a
  GPU run. Grounded OPSD was estimated over 2 h and needs the owner's approval first.
"""


def _risks(m: Mapping[str, Any]) -> str:
    tr = m["mix"]["train"]
    fills = {
        "@INJ@": f"{m['gold_injected']:,}",
        "@NG@": f"{m['links']['grounded_rows']:,}",
        "@INJP@": f"{m['gold_injected'] / m['links']['grounded_rows']:.1%}",
        "@CS@": f"{m['urls']['chunks_shown']:,}",
        "@STR@": f"{tr['small_talk']['realised']:,}",
        "@STT@": f"{tr['small_talk']['target']:,}",
        "@STS@": f"{tr['small_talk']['shortfall']:,}",
        "@STA@": f"{m['domain_variant']['train']['abcd']['small_talk']:,}",
    }
    out = RISKS
    for k, v in fills.items():
        out = out.replace(k, v)
    return out


def _domain_section(m: Mapping[str, Any]) -> list[str]:
    """Domain x variant per split, with the split names of this report (not `dev` / `eval`)."""
    out = [
        "",
        "## Domain x variant",
        "",
        "Domain = MultiDoc2Dial domain of the conversation or `abcd`. ABCD-native `not_covered` "
        "rows show MultiDoc2Dial chunks retrieved for a retail message: **assumed irrelevant**, "
        "not labelled. Small talk is almost all ABCD and grounded rows are all MultiDoc2Dial.",
    ]
    for s in ("train", "dev", "eval"):
        per = m["domain_variant"][s]
        out += ["", f"{SPLIT_NAMES[s]}:", ""]
        out += gr._table(
            ["domain", *gr.VARIANTS],
            [[d, *(per[d].get(v, 0) for v in gr.VARIANTS)] for d in sorted(per)],
        )
    return out


# The tracker has no public artifact upload or run read; its `client` (an MlflowClient) is public
# and `credentials_in_env` is the public way to run it with the login, so those are used here.
def fetch_run_metrics(tracker: Tracker, run_id: str) -> dict[str, float]:
    with tracker.credentials_in_env():
        run = tracker.client.get_run(run_id)
    return {k: float(v) for k, v in run.data.metrics.items()}


def render(build: Path, run_id: str, run_metrics: Mapping[str, float], sha: str) -> str:
    m = json.loads((build / GROUNDED_MANIFEST).read_text("utf-8"))
    meta = json.loads((build / ".stages" / "retrieve.meta.json").read_text("utf-8"))
    rows = gr._read_rows(build / GROUNDED_SFT_TRAIN, SFTRow)
    dev = gr._read_rows(build / "grounded/sft/dev.jsonl", SFTRow)
    dup = {"train": duplicate_text_rows(rows), "dev": duplicate_text_rows(dev)}
    out = [
        "# Grounded pilot report (task G.4, refreshed in G.9)",
        "",
        f"Refreshed 2026-12-11 on main `{sha}` from the build of record: directory "
        f"`{build.name}` (config hash `4bf059a15474`, eval version {m['eval_version']}), MLflow "
        f"run `{run_id}` (build at `7772f3f`, task G.5). Variants grounded, not_covered, "
        "small_talk from the Phase -1 public data (MultiDoc2Dial plus ABCD, BM25 retrieval, "
        "labels by judge digest `e16652f726ba8e14`, claude-opus-5-5).",
        "",
        "**Status: pilot, local, unscored, not published.** `scored: false`, `--no-publish`; no "
        "dataset tag is pushed to the Hub and no model is trained on it. The grounded files are "
        "not Hub-freeze-checked. Template `provisional-last-user-v2` "
        f"(sha256 `{m['template']['sha256'][:16]}...`), retriever `top_k` {m['top_k']}, no "
        "citation markers and no raw urls in targets (ADR-018 amendments 3 to 5; amendment 3's "
        "verbatim-url rule is superseded by `{{link:n}}`).",
        "",
        "This replaces the report written at #44, which described the pre-G.8 build (train labels "
        "only, empty dev and eval, v0 layout, duplicate chunks, no link targets).",
        "",
        "Generated by `reports/data/make_grounded_pilot_report.py`.",
    ]
    out += _split_section(m, meta)
    out += _eval_section(m)
    out += _labelling_section(run_metrics, m)
    out += _variants_section(m)
    out += _dedup_section(m, dup)
    out += _links_section(m)
    out += _supports_section(m)
    out += gr._drops_section(m)
    out += _domain_section(m)
    out += _examples_section(rows, m)
    out += _risks(m).splitlines()
    out += [
        "",
        "## Next step",
        "",
        "Resume the v1 scoring of the ABCD items, rebuild scored, then owner approval for the GPU "
        "runs (plain vs grounded, SFT then OPSD, through `cxv queue`; one GPU, one job, memory "
        "watchdog on).",
        "",
    ]
    return "\n".join(out)


def key_numbers(m: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, float]]:
    """Params and metrics logged with the refresh run."""
    f = m["files"][f"grounded/eval/eval-grounded-v{m['eval_version']}.jsonl"]
    params = {
        "eval_sha256": f["sha256"],
        "template_sha256": m["template"]["sha256"],
        "link_phrases_sha256": m["links"]["phrases_sha256"],
        "scored": str(m["scored"]).lower(),
        "abcd_eval_with_v1_verdict": f"{ABCD_SCORED} of {f['by_source']['abcd']} (2026-12-11)",
    }
    metrics: dict[str, float] = {}
    for s in ("train", "dev", "eval"):
        for v in gr.VARIANTS:
            metrics[f"rows.{s}.{v}"] = float(m["rows"][s][v])
    metrics["links.appended"] = float(m["links"]["appended"])
    metrics["links.drop.url_not_in_context"] = float(m["links"]["drops"]["url_not_in_context"])
    metrics["links.phrases"] = float(len(m["links"]["phrases"]))
    metrics["dedup.chunks_dropped"] = float(m["chunk_filters"]["dup_text.chunks"])
    metrics["eval.items"] = float(f["rows"])
    return params, metrics


def log_refresh(
    tracker: Tracker,
    *,
    build_run: str,
    pr: str | None,
    git_sha: str,
    supersedes: str | None,
    artifacts: Sequence[Path],
    params: Mapping[str, str],
    metrics: Mapping[str, float],
) -> str:
    """Log the refresh as a run in the `cx-voice` experiment (tags, artifacts, key numbers)."""
    tags = {
        "cxv.session": SESSION,
        "cxv.task": TASK,
        "cxv.kind": "report",
        "cxv.source_run": build_run,
        "cxv.git_sha": git_sha,
    }
    if pr:
        tags["cxv.pr"] = pr
    run_id = tracker.create_child_run("report-refresh-G.9", tags=tags)
    try:
        tracker.log_params(run_id, params)
        tracker.log_metrics(run_id, metrics)
        with tracker.credentials_in_env():
            for path in artifacts:
                tracker.client.log_artifact(run_id, str(path))
    except BaseException:
        tracker.finish_run(run_id, ok=False)
        raise
    tracker.finish_run(run_id)
    if supersedes:
        tracker.set_tags(supersedes, {"cxv.superseded_by": run_id})
    return run_id


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    p.add_argument("build", type=Path)
    p.add_argument("run_id")
    p.add_argument("out", type=Path)
    p.add_argument("--sha", required=True)
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--log-mlflow", action="store_true")
    p.add_argument("--pr", default=None)
    p.add_argument("--git-sha", default=None, help="commit the reports were rendered at (tag)")
    p.add_argument("--supersedes", default=None, help="older report run id to mark superseded")
    p.add_argument("--extra-artifact", type=Path, action="append", default=[])
    a = p.parse_args(argv)
    tracker = Tracker(load_settings(a.env_file))
    tracker.check_server()
    a.out.write_text(
        render(a.build, a.run_id, fetch_run_metrics(tracker, a.run_id), a.sha), "utf-8"
    )
    if a.log_mlflow:
        m = json.loads((a.build / GROUNDED_MANIFEST).read_text("utf-8"))
        params, metrics = key_numbers(m)
        rid = log_refresh(
            tracker,
            build_run=a.run_id,
            pr=a.pr,
            git_sha=a.git_sha or a.sha,
            supersedes=a.supersedes,
            artifacts=[a.out, *a.extra_artifact],
            params=params,
            metrics=metrics,
        )
        print(f"mlflow run {rid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
