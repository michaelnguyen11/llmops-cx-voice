"""Render ``reports/data/grounded-pilot.md`` (task G.4) from a grounded build, CPU only.

Reuses the table sections and the seeded example picker of ``cx_voice.data.grounded_report``.
Numbers come from ``grounded/manifest.json``, the label-run report and the train rows; the
citation split and the converted-row marker are measured here. The converted marker needs the
labelled pickle (``--labelled``, ``(convs, chunks, LabelReport)`` written by the label stage): a
MultiDoc2Dial ``not_covered`` row is converted when the same turn passes the grounded rules.

Usage::

    uv run python reports/data/make_grounded_pilot_report.py <build dir containing grounded/> \\
        <label-report.json> <labelled.pkl> reports/data/grounded-pilot.md --sha <main sha>
"""

# ruff: noqa: E501  (report prose and tables are long lines on purpose)

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cx_voice.common.schemas import SFTRow
from cx_voice.data import grounded_report as gr
from cx_voice.data.variants import GROUNDED_MANIFEST, GROUNDED_SFT_TRAIN, _grounded_reason

DOC_CHUNK_CHARS = 600
"""A document chunk longer than this is cut in the report only (marked)."""
QUESTION_CHARS = 700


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


def converted_ids(pkl: Path, rows: Sequence[SFTRow]) -> set[str]:
    """Ids of MultiDoc2Dial not_covered rows whose turn also passes the grounded rules."""
    with pkl.open("rb") as f:  # our own label-stage output, not downloaded data
        convs, _chunks, _rep = pickle.load(f)  # noqa: S301
    labels: dict[str, Any] = {}
    replies: dict[str, str] = {}
    for c in convs:
        for t, lab in (c.meta.get("grounding_labels") or {}).items():
            key = f"{c.conversation_id}#{t}"
            labels[key] = lab
            replies[key] = c.turns[int(t)].text.strip()
    out: set[str] = set()
    for r in rows:
        if r.variant == "not_covered" and r.source == "multidoc2dial" and r.id in labels:
            lab = labels[r.id]
            supports = [k for k, v in lab["chunks"].items() if v == "supports"]
            if _grounded_reason(replies[r.id], lab, supports) is None:
                out.add(r.id)
    return out


@dataclass
class CitationStats:
    """Counts over the shown chunks of the train rows (CPU only)."""

    per_row: Counter[int] = field(default_factory=Counter)
    """Grounded rows by number of supporting chunk ids."""
    per_row_distinct: Counter[int] = field(default_factory=Counter)
    """Grounded rows by number of distinct supporting chunk texts."""
    urls: int = 0
    injected: int = 0
    dup_rows: Counter[str] = field(default_factory=Counter)
    """Rows (by variant) showing at least two chunks with identical text."""
    multi_with_dup: int = 0
    """Multi-support rows that contain a duplicated supporting chunk."""
    multi_one_text: int = 0
    """Multi-support rows whose supporting chunks all have the same text."""


def citation_split(rows: Sequence[SFTRow]) -> CitationStats:
    """Supporting chunks per grounded row (by id and by distinct text), url chunks, injected
    gold, and rows that show the same chunk text twice (cross-doc_id copies)."""
    st = CitationStats()
    for r in rows:
        if r.rag_context is None:
            continue
        texts = [c.content for c in r.rag_context]
        if len(set(texts)) < len(texts):
            st.dup_rows[r.variant or ""] += 1
        if r.variant != "grounded" or r.retrieval is None:
            continue
        rt = r.retrieval
        distractors, retrieved = set(rt.distractor_ids or []), set(rt.retrieved_ids or [])
        sup = [c for c in r.rag_context if c.id not in distractors]
        distinct = len({c.content for c in sup})
        st.per_row[len(sup)] += 1
        st.per_row_distinct[distinct] += 1
        if len(sup) > 1:
            st.multi_with_dup += distinct < len(sup)
            st.multi_one_text += distinct == 1
        st.urls += sum(1 for c in r.rag_context if c.url)
        st.injected += any(c.id not in retrieved for c in sup)
    return st


def _dup_note(row: SFTRow) -> list[str]:
    """A note when two shown chunks have identical text (copies from sibling doc_ids)."""
    seen: dict[str, int] = {}
    pairs: list[str] = []
    for n, c in enumerate(row.rag_context or [], 1):
        if c.content in seen:
            pairs.append(f"[{seen[c.content]}] and [{n}]")
        seen.setdefault(c.content, n)
    if not pairs:
        return []
    return [
        "",
        f"Note: chunks {', '.join(pairs)} have identical text (the same section under different "
        "doc_ids; see the duplicate-chunk risk). Numbers follow the rag_context order.",
    ]


def _example(row: SFTRow, converted: set[str], hold: dict[str, str]) -> list[str]:
    last = _shorten_last(row.messages[-2].content)
    tag = ""
    if row.variant == "not_covered":
        if row.id in converted:
            tag = "; CONVERTED (grounded-eligible turn, option (a))"
        elif row.source == "multidoc2dial":
            tag = "; natural (no usable grounded reply)"
        else:
            tag = "; ABCD-native"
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
        *_dup_note(row),
    ]


def _examples_section(rows: Sequence[SFTRow], conv: set[str], m: dict[str, Any]) -> list[str]:
    out = ["", "## 20 rendered examples per variant", ""]
    out += [
        "Seeded random picks (seed `grounded_report.EXAMPLE_SEED`, per variant), shown as trained: "
        "the last user message (documents block, then the customer text) and the target. Earlier "
        f"turns are not shown. Each document chunk is cut at {DOC_CHUNK_CHARS} characters and the "
        f"customer text at {QUESTION_CHARS} in this report only (cuts are marked).",
        "",
        "> The document layout shown is the provisional v0 template (`provisional-last-user-v0`, "
        "`[n]` list labels before each chunk title). G.8 changes it (no inline `[n]` citation "
        "markers; a chunk url is shown only when the chunk has one). Rows are re-rendered then.",
        "",
        f"Chunk text can contain its own `[n]` link marks ({m['chunks_with_bracket_numbers']:,} "
        "shown chunks); these are not citations.",
    ]
    for variant in gr.VARIANTS:
        out += ["", f"### {variant}", ""]
        picks = gr._examples(list(rows), variant, 20)
        for i, row in enumerate(picks, 1):
            assert isinstance(row, SFTRow)
            out += [f"Example {i}.", "", *_example(row, conv, m["hold_sources"]), ""]
    return out


def _labelling_section(lr: dict[str, Any], m: dict[str, Any]) -> list[str]:
    g, h = lr["gold_labels"], lr["retrieved_only_labels"]
    labels = ["supports", "partial", "irrelevant"]
    gs = m["grounded_share"]
    elig = gs["grounded_supply_before_conversion"]
    lab_elig = gs["labelled_eligible_turns"]
    out = ["", "## Labelling (G.3)", ""]
    out += [
        f"- Train turns sent: {lr['sent']:,}; labelled: {lr['labelled']:,}; "
        f"inconsistent (no usable verdict): {lr['failures']['inconsistent']}.",
        f"- Judge `{lr['model']}`, digest `{lr['judge_digest']}`, backend `{lr['backend']}` "
        f"(CLI {lr['cli_version']}), {lr['wall_seconds'] / 3600:.1f} h wall.",
        f"- Grounded-eligible: {elig:,} ({elig / lab_elig:.0%} of {lab_elig:,} labelled eligible "
        "turns), before conversion to not_covered.",
        f"- Turns with factual claims {lr['has_factual_claims']:,}; turns with all claims "
        f"supported {lr['all_claims_supported']:,} (of {lr['labelled']:,}; this includes turns "
        "with no factual claims, which count as all-supported, so it is larger than the "
        "claims count).",
        "",
        "Chunk labels (one label per chunk shown to the judge):",
        "",
    ]
    out += gr._table(
        ["chunk kind", *labels, "total"],
        [
            ["gold (MultiDoc2Dial reference sections)", *(g[k] for k in labels), sum(g.values())],
            ["retrieved only", *(h[k] for k in labels), sum(h.values())],
            [
                "all",
                *(lr["chunk_labels"][k] for k in labels),
                sum(lr["chunk_labels"].values()),
            ],
        ],
    )
    return out


def _variants_section(m: dict[str, Any]) -> list[str]:
    tr = m["mix"]["train"]
    gs = m["grounded_share"]
    cv = m["converted"]
    fo = cv["filler_only"]
    out = ["", "## Variant counts (train; dev and eval are empty)", ""]
    out += gr._table(
        ["variant", "available", "target", "planned", "realised", "converted", "shortfall"],
        [
            [
                v,
                *(
                    tr[v][k]
                    for k in (
                        "available",
                        "target",
                        "planned",
                        "realised",
                        "converted",
                        "shortfall",
                    )
                ),
            ]
            for v in gr.VARIANTS
        ],
    )
    out += [
        "",
        f"Available grounded {tr['grounded']['available']:,} is before option (a); "
        f"{tr['not_covered']['converted']:,} are converted to not_covered, leaving "
        f"{tr['grounded']['realised']:,}. Small talk binds: {tr['small_talk']['available']:,} "
        f"available against a {tr['small_talk']['target']:,} target (shortfall "
        f"{tr['small_talk']['shortfall']:,}), after the {m['constants']['max_small_talk_dup']}-per-"
        "identical-exchange cap.",
        "",
        f"not_covered: {tr['not_covered']['planned']:,} planned, "
        f"{tr['not_covered']['realised']:,} realised, shortfall {tr['not_covered']['shortfall']} "
        "(shortfall counts the mix, before the write-time drops). The gap of "
        f"{tr['not_covered']['planned'] - tr['not_covered']['realised']} rows is the "
        f"`not_covered.abcd_no_retrieval` drop ({m['drops'].get('not_covered.abcd_no_retrieval', 0)}): "
        "ABCD-native rows whose retrieval returned no chunk.",
        "",
        f"- Share check (`min_grounded_share`): grounded share {gs['share']:.3f} against the "
        f"minimum {gs['min_grounded_share']} (ok: {gs['ok']}; measure: {gs['measure']}, "
        f"{gs['grounded_rows']:,} grounded rows over {gs['labelled_eligible_turns']:,} labelled "
        "eligible turns).",
        "- Option (a) (owner decision 2026-12-10, ADR-018 amendment 2): "
        f"{cv['rows']:,} grounded-eligible turns converted to not_covered, by domain: "
        + ", ".join(f"{d} {n}" for d, n in sorted(cv["rows_by_split_domain"]["train"].items()))
        + ". Their target is an ABCD hold turn; supports and partial chunks are removed.",
        f"- Answer-in-context exclusions: {cv['answer_in_context_excluded']['train']:,} "
        "convertible turns were left out because earlier agent turns already cover at least 50% "
        "of the real reply's content words.",
        f"- Filler-only shares (rows whose distractors are all cross-domain fillers): converted "
        f"{fo['converted_filler_rows']}/{fo['converted_rows']:,} = {fo['converted_share']:.1%}; "
        f"grounded {fo['grounded_filler_rows']:,}/{fo['grounded_rows']:,} = "
        f"{fo['grounded_share']:.1%}. Converted rows always keep a same-domain irrelevant "
        "chunk, grounded rows often do not: a possible shortcut, watched in eval.",
        f"- Rows written: SFT train {m['files']['grounded/sft/train.jsonl']['rows']:,}, OPSD "
        f"{m['files']['grounded/opsd/voice.jsonl']['rows']:,} (one grounded row over the OPSD "
        "12,000-character guard).",
    ]
    return out


def _citation_section(st: CitationStats, m: dict[str, Any]) -> list[str]:
    n = sum(st.per_row.values())
    multi = n - st.per_row[1]
    d = st.per_row_distinct
    d_multi = n - d[1]
    nc = m["mix"]["train"]["not_covered"]["realised"]
    return [
        "",
        "## Citation split (measured CPU only on `sft/train.jsonl`)",
        "",
        f"- {n:,} grounded rows.",
        f"- By chunk id: {st.per_row[1]:,} have exactly 1 supporting chunk; {multi:,} have several "
        f"({st.per_row[2]:,} with 2, {st.per_row[3]:,} with 3, {st.per_row[4]:,} with 4).",
        f"- By distinct text (the same text under different doc_ids counts once): {d[1]:,} have "
        f"1 distinct supporting text and {d_multi:,} have 2 or more ({d[2]:,} with 2, {d[3]:,} "
        f"with 3, {d[4]:,} with 4). Of the {multi:,} multi-id rows, {st.multi_with_dup:,} contain a "
        f"duplicated supporting chunk and in {st.multi_one_text:,} all supporting chunks have the "
        "same text, so only one distinct source is shown. The id-based split overstates "
        "multi-source rows.",
        f"- Duplicate chunk text: {st.dup_rows['grounded']:,} of {n:,} grounded rows "
        f"({st.dup_rows['grounded'] / n:.1%}) and {st.dup_rows['not_covered']:,} of {nc:,} "
        "not_covered rows show at least two chunks with identical text (copies from sibling "
        "MultiDoc2Dial doc_ids).",
        f"- {st.urls} chunks carry a url (MultiDoc2Dial has none).",
        f"- {st.injected:,} grounded rows show a gold section the retriever did not return (gold "
        f"injected beyond retrieval; the manifest `gold_injected` is {m['gold_injected']:,}).",
        "",
        "Supporting chunks = shown chunks that are not distractors (`retrieval.distractor_ids`).",
        "",
        "## Citations: pending design (G.8)",
        "",
        'The owner decided on 2026-12-10: "if the chunks have citation url, then use it. If they '
        "don't have, then use no links\". Consequences:",
        "",
        "- Inline `[n]` markers are dropped from targets.",
        "- The model may only copy a shown chunk's url verbatim.",
        "- A contract PR (G.8) replaces the Claude cite stage with a CPU-only url-provenance "
        "rule. This build is `cite.mode: none` and does not use it.",
        "- MultiDoc2Dial has no urls, so the pilot model sees no links in training. Link "
        "behaviour cannot be learned or evaluated from this data; it needs the OSCAR `oscar_rag` "
        "chunks.",
    ]


TOKENS_AND_TIME = """
## Token lengths and time estimates (from `docs/runbooks/grounded-training.md`, G.6)

Qwen/Qwen3.5-4B tokenizer, thinking off, student system message and role markers counted.
Measured 2026-12-09 on a seeded approximation and on the whole pool (24,475 turns); the 281 real
G.4 sample rows agree within 3% at p99. The full build was not
re-tokenised in this report.

| View | n | p50 | p90 | p99 | max |
|---|---|---|---|---|---|
| SFT row, grounded (whole pool) | 24,475 | 316 | 515 | 713 | 1,535 |
| OPSD student prompt, grounded (whole pool) | 24,475 | 289 | 483 | 676 | 1,521 |
| Teacher view, grounded (whole pool) | 24,475 | 398 | 592 | 785 | 1,630 |
| Plain SFT row | 1,000 | 159 | 317 | 501 | 745 |

SFT p99 is 713 tokens. The binding length is the OPSD teacher view (max 1,630 plus
`max_completion_length` 128 against `max_length` 4096). SFT `max_length` is 3072.

Time estimates are derived, not measured (no 4B throughput exists on the GB10 yet). 213 TFLOPS is a
third-party `mmapeak` run on a DGX Spark; about 125 TFLOPS is the dense BF16 figure implied by
NVIDIA's sparse FP4 number. MFU 15-35%, plus fixed cost per micro-batch and start-up.

| Run | Work | Tokens per micro-batch (padded) | at 213 TFLOPS | at 125 TFLOPS |
|---|---|---|---|---|
| Plain SFT | 38k rows x 2 epochs = 19,000 micro-batches (4,750 steps), with eval | 1,182 | 3.3-7.7 h | 5.1-12.0 h |
| Grounded SFT, as G.4 stood (small talk bound, ~3.6k rows) | 1,800 micro-batches (450 steps), no eval | 2,029 | 0.4-1.0 h | 0.7-1.6 h |
| Grounded SFT, if small talk does not bind (~25k rows) | 12,500 micro-batches (3,125 steps), no eval | 2,021 | 2.8-6.5 h | 4.4-10.4 h |
| Plain OPSD | 500 steps x 16 prompts | student 1,545-1,662, teacher 1,923-2,019 | 1.3-3.1 h | 1.6-3.8 h |
| Grounded OPSD | 500 steps x 16 prompts | student 2,325-2,438, teacher 2,686-2,799 | 1.5-3.5 h | 2.0-4.6 h |

The two grounded SFT rows predate this full build, which has 14,107 grounded and 21,919 SFT rows: 2 epochs is about 11k micro-batches at batch 4 (arithmetic here, not in the runbook), between the two rows and nearer the second. OPSD is capped at 500 steps x 16 = 8,000 prompts, under one pass over the 21,918 OPSD rows. **Grounded OPSD runs over 2 h at either peak
(up to 4.6 h) and needs the owner's approval first** (CLAUDE.md: GPU jobs over 2 hours).
"""


RISKS = """
## Risks and open items

- **Train/serve gap.** The fine-tuned Qwen replaces Sonnet 5.5 in the existing chatbot. The
  harness is unchanged and still calls `/search/mop`, which returns about 20 chunks (up to
  1,024 tokens each), while training uses `top_k` 3 plus 1-2 distractors. A 20-chunk prompt does
  not fit `max_length` (3072 SFT, 4096 OPSD). In addition, @INJ@ of @NG@ grounded rows (@INJP@)
  show gold injected beyond retrieval (MultiDoc2Dial BM25 recall@3 is about 0.20), so the pilot
  over-represents "the answer is in the docs".
- **Duplicate chunk text across doc_ids** (new in this report). @DG@ grounded rows and @DN@
  not_covered rows show two chunks with identical text. The retrieve-stage fix 07c1e1c drops stale
  versions within one `doc_id` only, so copies of a section under sibling `doc_id`s pass. The
  model trains on repeated context, and the 1-vs-several supporting split overstates multi-source
  rows (see Citation split). Follow-up, before any GPU run: dedupe by content text in the G.2
  retrieve stage and rebuild.
- **No links in training** (see Citations, G.8).
- **The prompt layout is provisional** (`provisional-last-user-v0`); the owner deferred it. A
  model is only valid with the template sha256 it was trained on.
- **Every dev and eval doc_id is also in train** (262/262 dev, 234/234 eval): eval measures new
  conversations over seen documents, not unseen documents.
- **`/search/mop` is missing fields** (returns `{title, url, content}` only: no tags, `docId`,
  domain or dates). This is the Phase 0 item.
- **`cxv train run` (2.1) is a stub.** It must inject the `grounded/...` files, skip an empty dev
  set (`val_dataset` is left out), and run a teacher-view pre-flight token check.
- **Dev and eval labelling is open**: about 2.8k calls; it needs the owner. Until then dev and
  eval have no grounded rows, there is no eval during SFT and no grounded eval file.
- **Small-talk shortfall and domain cue.** @STR@ realised against a @STT@ target (shortfall
  @STS@), and @STA@ of @STR@ small-talk rows are ABCD, so small talk is almost all ABCD: the
  model can learn "retail message means small talk or hold". The grounded rows are all
  MultiDoc2Dial domains. Watch abstention accuracy by domain in eval.
- **The eval hedged-answer classifier is rule-based**; hand-audited precision is about 70-80%
  (G.7 F1; 80/100 on ABCD hold turns), so `hedged_answer_rate` is indicative.
- **`EvalItem.domain` contract idea.** Domain is derived from the item today (items with no
  derivable domain are refused); a `domain` field on `EvalItem` is a contract change for the
  architect.
- **Split rename pending.** The owner decided to rename the splits to train / validation / test
  (dev becomes validation, the frozen eval becomes test). It lands in a separate PR; this report
  keeps the current names (train, dev, eval).
- **eval-vE mixed-keys loading risk** (pre-existing, plain pipeline). The HF `datasets` JSON
  loader infers the schema from the first chunk of a file, so an eval-vE JSONL whose rows do not
  share one key set (or whose nested fields change type) can fail to load or load with dropped
  fields. Grounded rows avoid this (uniform keys, nested fields as JSON strings, see
  `schemas.jsonl_dict`); the plain eval-vE file has not been checked the same way.
"""


def _risks(m: dict[str, Any], st: CitationStats) -> str:
    tr = m["mix"]["train"]
    ng = sum(st.per_row.values())
    fills = {
        "@INJ@": f"{st.injected:,}",
        "@NG@": f"{ng:,}",
        "@INJP@": f"{st.injected / ng:.1%}",
        "@STR@": f"{tr['small_talk']['realised']:,}",
        "@STT@": f"{tr['small_talk']['target']:,}",
        "@STS@": f"{tr['small_talk']['shortfall']:,}",
        "@STA@": f"{m['domain_variant']['train']['abcd']['small_talk']:,}",
        "@DG@": f"{st.dup_rows['grounded']:,}",
        "@DN@": f"{st.dup_rows['not_covered']:,}",
    }
    out = RISKS
    for k, v in fills.items():
        out = out.replace(k, v)
    return out


def render(build: Path, label_report: Path, pkl: Path, sha: str) -> str:
    m = json.loads((build / GROUNDED_MANIFEST).read_text("utf-8"))
    lr = json.loads(label_report.read_text("utf-8"))
    rows = gr._read_rows(build / GROUNDED_SFT_TRAIN, SFTRow)
    conv = converted_ids(pkl, rows)
    st = citation_split(rows)
    out = [
        "# Grounded pilot report (task G.4, ADR-018)",
        "",
        f"Build date 2026-12-10, main `{sha}`. Full train build of the grounded variants "
        "(grounded, not_covered, small_talk) from the Phase -1 public data: MultiDoc2Dial "
        "plus ABCD, BM25 retrieval, labels by judge digest `e16652f726ba8e14` "
        "(claude-opus-5-5).",
        "",
        "**Status: pilot, no-cite (`cite.mode: none`), not published.** No dataset tag is pushed "
        "to the Hub and no model is trained on it. Only train turns are labelled, so dev and "
        "eval are empty. Template `provisional-last-user-v0` "
        f"(sha256 `{m['template']['sha256'][:16]}...`), retriever `top_k` {m['top_k']}.",
        "",
        "Generated by `reports/data/make_grounded_pilot_report.py`.",
    ]
    out += _labelling_section(lr, m)
    out += _variants_section(m)
    out += gr._drops_section(m)
    out += gr._domain_section(m)
    out += [
        "",
        f"Cue: small talk is almost all ABCD ({m['domain_variant']['train']['abcd']['small_talk']:,} "
        f"of {m['mix']['train']['small_talk']['realised']:,} rows), grounded rows are all "
        "MultiDoc2Dial, and ABCD has no grounded rows.",
    ]
    out += _citation_section(st, m)
    out += TOKENS_AND_TIME.splitlines()
    out += _examples_section(rows, conv, m)
    out += _risks(m, st).splitlines()
    out += [
        "",
        "## Next step",
        "",
        "Owner approval for the GPU runs: plain vs grounded, SFT then OPSD, through `cxv queue` "
        "(one GPU, one job, memory watchdog on; grounded OPSD is over 2 h).",
        "",
    ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    p.add_argument("build", type=Path)
    p.add_argument("label_report", type=Path)
    p.add_argument("labelled", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sha", required=True)
    a = p.parse_args(argv)
    a.out.write_text(render(a.build, a.label_report, a.labelled, a.sha), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
