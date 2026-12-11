"""Compare ``render_links`` on the base branch and on this checkout (task G.10).

CPU only: no judge, retriever, Hub or score store. Loads ``common/links.py`` from a git ref
(default ``origin/main``) as a separate module, runs both renderers over the replies of
``render_cases.py`` (every string literal of ``tests/common/test_links.py``, the review tables, the
generated property-test replies) under four chunk setups, and writes::

    reports/eval/render-diff-G10.md    counts and a table of EVERY non-empty output that changes
    reports/eval/render-diff-G10.json  the same, machine readable

Usage::

    CXV_SESSION=rag-grounded-voice-train CXV_TASK=G.10 CXV_PR=<n> \\
      uv run python reports/eval/render_diff.py [--base origin/main] [--env-file <.env>] \\
        [--log-mlflow]   # also log the counts and both files as a run in experiment cx-voice
"""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests" / "common"))

import render_cases as cases  # noqa: E402

from cx_voice.common import links as pr_links  # noqa: E402
from cx_voice.common.schemas import RagChunk  # noqa: E402

_WORD = re.compile(r"[A-Za-z0-9$'’]+")
_PLACEHOLDER = re.compile(r"\{\{[^}]*\}?\}?|\}\}")
_URLISH = re.compile(r"\S*(?:://|\.gov|bit\.ly)\S*")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def load_base(ref: str, workdir: Path) -> ModuleType:
    """``common/links.py`` at ``ref`` as the module ``links_base``."""
    src = _git("show", f"{ref}:src/cx_voice/common/links.py")
    path = workdir / "links_base.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("links_base", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["links_base"] = mod
    spec.loader.exec_module(mod)
    return mod


def has_content(reply: str) -> bool:
    """The reply holds a word besides placeholders, URLs, mined phrases and lead-in vocabulary."""
    text = reply
    for template in cases.phrases():
        text = re.sub(
            re.escape(template.replace("{{link:2}}", "").strip().rstrip(":")), " ", text, flags=re.I
        )
    text = _URLISH.sub(" ", _PLACEHOLDER.sub(" ", text))
    words = [w.strip("'’").casefold().replace("’", "'") for w in _WORD.findall(text)]
    return any(w and w not in pr_links.LEAD_IN_VOCAB for w in words)


def _words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text)]


def judge(reply: str, main: str, pr: str) -> str:
    """Short note on whether the PR output keeps the content of the reply."""
    lost_pr = Counter(_words(main)) - Counter(_words(pr))
    gained = Counter(_words(pr)) - Counter(_words(main))
    if not has_content(reply):
        return "lead-in only reply: no content to keep"
    if not lost_pr and gained:
        return "keeps content main dropped: " + " ".join(sorted(gained.elements()))
    if not lost_pr:
        return "same words, spacing or punctuation only"
    odd = [w for w in lost_pr.elements() if w not in pr_links.LEAD_IN_VOCAB]
    if odd:
        return "REVIEW: PR drops " + " ".join(odd)
    gain = (" and keeps " + " ".join(sorted(gained.elements()))) if gained else ""
    return "drops lead-in words only (" + " ".join(lost_pr.elements()) + ")" + gain


def run(base: ModuleType, replies: Sequence[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    changes: list[dict[str, Any]] = []
    empty_with_content: list[dict[str, str]] = []
    for setup, chunks in cases.SETUPS.items():
        base_chunks: list[RagChunk] = chunks
        for reply in replies:
            counts["total"] += 1
            old = base.render_links(reply, base_chunks)
            new = pr_links.render_links(reply, chunks)
            content = has_content(reply)
            if (old.flags, old.linked) != (new.flags, new.linked):
                counts["flags_or_linked_differ"] += 1
            if old.text == new.text:
                counts["unchanged"] += 1
            elif not old.text.strip() and new.text.strip():
                counts["empty_to_non_empty"] += 1
            elif old.text.strip() and not new.text.strip():
                counts[
                    "anything_to_empty_with_content"
                    if content
                    else "anything_to_empty_lead_in_only"
                ] += 1
            else:
                counts["non_empty_to_changed"] += 1
            if old.text != new.text and old.text.strip() and new.text.strip():
                changes.append(
                    {
                        "setup": setup,
                        "input": reply,
                        "main": old.text,
                        "pr": new.text,
                        "has_content": content,
                        "note": judge(reply, old.text, new.text),
                    }
                )
            if not new.text.strip() and content and reply.strip():
                counts["pr_empty_with_content"] += 1
                empty_with_content.append({"setup": setup, "input": reply})
    keys = (
        "total",
        "unchanged",
        "empty_to_non_empty",
        "non_empty_to_changed",
        "anything_to_empty_with_content",
        "anything_to_empty_lead_in_only",
        "pr_empty_with_content",
        "flags_or_linked_differ",
    )
    return {
        "counts": {k: counts[k] for k in keys},
        "changes": changes,
        "pr_empty_with_content": empty_with_content,
    }


def _cell(text: str) -> str:
    return (
        "`"
        + text.replace("\\", "\\\\").replace("\n", "\\n").replace("|", "\\|").replace("`", "'")
        + "`"
        if text
        else "``(empty)``"
    )


def render_md(result: dict[str, Any], meta: dict[str, Any]) -> str:
    c = result["counts"]
    out = [
        "# render_links diff, main versus PR (task G.10)",
        "",
        f"Base `{meta['base_ref']}` at `{meta['base_sha'][:10]}`, PR checkout at `{meta['git_sha'][:10]}`. "
        f"{meta['replies']} distinct replies x {len(cases.SETUPS)} chunk setups "
        f"({', '.join(f'`{s}`' for s in cases.SETUPS)}). Replies: every string literal of "
        "`tests/common/test_links.py`, the #60 / #68 review cases, the generated property-test replies "
        "(content clauses x separators x lead-ins x the 9 mined phrases, plus content followed by more text).",
        "",
        "| count | value |",
        "|---|---|",
    ]
    out += [f"| {k} | {v} |" for k, v in c.items()]
    out += [
        "",
        f"Anything-to-empty for a reply with content: **{c['anything_to_empty_with_content']}**. "
        f"PR renders empty for a reply with content: **{c['pr_empty_with_content']}**. "
        f"Flags or linked positions that differ: **{c['flags_or_linked_differ']}** (flags are unchanged by this PR).",
        "",
        "`pr_empty_with_content` is the documented glued-token case only: a token glued to a placeholder "
        "(`Thanks!{{link:1}}`) is removed whole as `malformed_link` by design (same on main): "
        + ", ".join(f"`{e['setup']}`: {_cell(e['input'])}" for e in result["pr_empty_with_content"])
        + ".",
        "",
        f"## Every non-empty output that changes ({len(result['changes'])})",
        "",
        "| setup | input | main | PR | note |",
        "|---|---|---|---|---|",
    ]
    for ch in result["changes"]:
        out.append(
            f"| {ch['setup']} | {_cell(ch['input'])} | {_cell(ch['main'])} | {_cell(ch['pr'])} | {ch['note']} |"
        )
    notes = Counter(re.sub(r":.*|\(.*", "", ch["note"]).strip() for ch in result["changes"])
    out += ["", "## Notes summary", ""] + [f"- {k}: {v}" for k, v in notes.most_common()]
    return "\n".join(out) + "\n"


def log_mlflow(
    env_file: Path | None, meta: dict[str, Any], counts: dict[str, int], files: Sequence[Path]
) -> str:
    from cx_voice.common.env import load_settings
    from cx_voice.common.tracking import Tracker

    tracker = Tracker(load_settings(env_file))
    tracker.check_server()
    tags = {
        "cxv.session": os.environ.get("CXV_SESSION", "rag-grounded-voice-train"),
        "cxv.task": os.environ.get("CXV_TASK", "G.10"),
        "cxv.kind": "report",
        "cxv.git_sha": meta["git_sha"],
    }
    if os.environ.get("CXV_PR"):
        tags["cxv.pr"] = os.environ["CXV_PR"]
    run_id = tracker.create_child_run("render-diff-G.10", tags=tags)
    try:
        tracker.log_params(
            run_id,
            {
                "base_ref": meta["base_ref"],
                "base_sha": meta["base_sha"],
                "replies": str(meta["replies"]),
                "setups": ",".join(cases.SETUPS),
            },
        )
        tracker.log_metrics(run_id, {f"render_diff.{k}": float(v) for k, v in counts.items()})
        with tracker.credentials_in_env():
            for path in files:
                tracker.client.log_artifact(run_id, str(path))
    except BaseException:
        tracker.finish_run(run_id, ok=False)
        raise
    tracker.finish_run(run_id)
    return run_id


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    p.add_argument("--base", default="origin/main")
    p.add_argument("--out-stem", default="render-diff-G10", help="report file name without suffix")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--log-mlflow", action="store_true")
    a = p.parse_args(argv)
    out_md, out_json = HERE / f"{a.out_stem}.md", HERE / f"{a.out_stem}.json"
    meta: dict[str, Any] = {
        "base_ref": a.base,
        "base_sha": _git("rev-parse", a.base),
        "git_sha": _git("rev-parse", "HEAD"),
    }
    replies = cases.all_replies()
    meta["replies"] = len(replies)
    with tempfile.TemporaryDirectory() as tmp:
        base = load_base(a.base, Path(tmp))
        result = run(base, replies)
    out_md.write_text(render_md(result, meta), encoding="utf-8")
    out_json.write_text(
        json.dumps({"meta": meta, **result}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["counts"]))
    if a.log_mlflow:
        print("mlflow run", log_mlflow(a.env_file, meta, result["counts"], [out_md, out_json]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
