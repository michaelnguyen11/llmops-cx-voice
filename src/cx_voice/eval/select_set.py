"""Sweep selection set (task 4.1): a fixed, seeded prompt set drawn from a dataset's ``sft/test``.

Used to pick hyperparameter-sweep winners (owner-delegated sweep, workstream C). It is NOT the
frozen eval (``eval/eval-vE.jsonl``): sweep selection never touches the eval of record, so the
gate's numbers stay unbiased by the choice of winner. ``build`` refuses a file whose name or path
looks like an eval file.

Rules (deterministic, standard library only):

* A row is usable when its last message is a non-empty ``assistant`` turn (the reference) with at
  least one ``user`` turn before it.
* **One turn per conversation**: ``sft/test`` holds several prefixes of one conversation
  (``jira:1000#3``, ``jira:1000#11``); turns of one conversation are correlated, so one is kept,
  the one with the smallest ``sha256("<seed>:<id>")``. The conversation key is the id up to ``#``.
* **Stratified by source**, proportional allocation (largest remainder, ties by source name) with
  at least one item per source that has any; a source with fewer conversations than its share gives
  them all and the rest is reallocated.
* Within a source, conversations are taken in order of ``sha256("<seed>:<conversation>")``.
* The output rows are the input rows verbatim (same schema as ``sft/test``), sorted by id, written
  to ``selection-<sha12>.jsonl`` where ``sha12`` is the first 12 hex of the output's sha256, next to
  ``selection-<sha12>.json`` (the manifest: input file name and sha256, dataset label, seed, n,
  counts per source, conversations available per source, output sha256). The sha256 is the lineage
  key that every candidate's MLflow run records.

``python -m cx_voice.eval.select_set build --test <sft/test.jsonl> --dataset <label>
[--n 300] [--seed 42] [--out <dir>]`` prints the manifest as JSON. Exit 3 on a refused input.
The label is ``<repo>@<40-hex commit> (<tag>)``, the dataset the file was taken from:
``cxv eval select`` matches it against the candidate's training dataset and refuses a label
with no commit (task 4.3).

Host code: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cx_voice.data.format import AI_WRITTEN_SOURCES

DEFAULT_N = 300
DEFAULT_SEED = 42
SELECTION_PREFIX = "selection-"
EXIT_REFUSED = 3


class SelectionError(ValueError):
    """A refused input (exit 3)."""


def _h(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def conversation_of(row_id: str) -> str:
    return row_id.split("#", 1)[0]


def usable(row: Mapping[str, Any]) -> bool:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    last = msgs[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant":
        return False
    content = last.get("content")
    if not isinstance(content, str) or not content.strip():
        return False
    return any(isinstance(m, dict) and m.get("role") == "user" for m in msgs[:-1])


def allocate(available: Mapping[str, int], n: int) -> dict[str, int]:
    """Proportional allocation of ``n`` over sources (largest remainder), capped by availability.

    Quotas are ``n * available / total``; each source gets the floor of its quota, the rest goes
    by largest fractional part (ties by source name). A source capped by its availability frees
    its excess, which is reallocated the same way over the others. Then every source with an item
    gets at least one (taken from the largest allocation) when ``n`` allows it.
    """
    total = sum(available.values())
    if n > total:
        raise SelectionError(f"asked for {n} items but only {total} conversations are usable")
    alloc = {s: 0 for s in available}
    left = n
    while left > 0:
        room = {s: available[s] - alloc[s] for s in available if available[s] > alloc[s]}
        weight = sum(available[s] for s in room)
        quotas = {s: left * available[s] / weight for s in room}
        add = {s: min(int(q), room[s]) for s, q in quotas.items()}
        rest = left - sum(add.values())
        for s in sorted(room, key=lambda s: (-(quotas[s] - int(quotas[s])), s)):
            if rest == 0:
                break
            if add[s] < room[s]:
                add[s] += 1
                rest -= 1
        for s, k in add.items():
            alloc[s] += k
        left = rest
    for s in sorted(k for k, v in available.items() if v > 0):
        if alloc[s] == 0:
            donor = max(sorted(alloc), key=lambda d: alloc[d])
            if alloc[donor] > 1:
                alloc[donor] -= 1
                alloc[s] = 1
    return alloc


def _read(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for index, raw in enumerate(line for line in fh if line.strip()):
            row = json.loads(raw)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise SelectionError(f"{path} row {index + 1} has no string id")
            rows.append(row)
    return rows


def select(rows: Sequence[Mapping[str, Any]], n: int, seed: int) -> list[Mapping[str, Any]]:
    """The selected rows, sorted by id. See the module docstring for the rules."""
    best: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not usable(row):
            continue
        conv = conversation_of(str(row["id"]))
        kept = best.get(conv)
        if kept is None or _h(seed, str(row["id"])) < _h(seed, str(kept["id"])):
            best[conv] = row
    by_source: dict[str, list[str]] = defaultdict(list)
    for conv, row in best.items():
        by_source[str(row.get("source") or "unknown")].append(conv)
    for convs in by_source.values():
        convs.sort(key=lambda c: _h(seed, c))
    alloc = allocate({s: len(c) for s, c in by_source.items()}, n)
    chosen = [best[c] for s, convs in by_source.items() for c in convs[: alloc[s]]]
    return sorted(chosen, key=lambda r: str(r["id"]))


def _looks_like_eval(path: Path) -> bool:
    return path.name.startswith("eval-") or "eval" in {p.name for p in path.parents}


def build(
    test_path: Path,
    out_dir: Path,
    dataset: str,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
    ai_written: bool = False,
) -> dict[str, Any]:
    """Write ``selection-<sha12>.jsonl`` + ``.json`` under ``out_dir``; return the manifest.

    Rows whose reply Claude wrote (ADR-023) are left out unless ``ai_written``."""
    if _looks_like_eval(test_path):
        raise SelectionError(
            f"{test_path} looks like the frozen eval: sweep selection never uses it"
        )
    if not test_path.is_file():
        raise SelectionError(f"{test_path} not found")
    if n <= 0:
        raise SelectionError("--n must be positive")
    rows = _read(test_path)
    if not ai_written:
        rows = [r for r in rows if r.get("source") not in AI_WRITTEN_SOURCES]
    chosen = select(rows, n, seed)
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in chosen)
    sha = hashlib.sha256(body.encode()).hexdigest()
    counts: dict[str, int] = defaultdict(int)
    for r in chosen:
        counts[str(r.get("source") or "unknown")] += 1
    convs: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if usable(r):
            convs[str(r.get("source") or "unknown")].add(conversation_of(str(r["id"])))
    manifest: dict[str, Any] = {
        "kind": "sweep_selection_set",
        "task": "4.1",
        "dataset": dataset,
        "source_file": test_path.name,
        "source_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "seed": seed,
        "n": len(chosen),
        "per_source": dict(sorted(counts.items())),
        "conversations_available": {s: len(c) for s, c in sorted(convs.items())},
        "sha256": sha,
        "file": f"{SELECTION_PREFIX}{sha[:12]}.jsonl",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / manifest["file"]).write_text(body, encoding="utf-8")
    (out_dir / f"{SELECTION_PREFIX}{sha[:12]}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows and manifest of a selection file; refuses when its sha256 does not match."""
    manifest_path = path.with_suffix(".json")
    if not path.is_file() or not manifest_path.is_file():
        raise SelectionError(f"{path} or its manifest {manifest_path.name} is missing")
    manifest = json.loads(manifest_path.read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get("sha256"):
        raise SelectionError(f"{path} does not match the sha256 in {manifest_path.name}")
    if manifest.get("kind") != "sweep_selection_set":
        raise SelectionError(f"{manifest_path.name} is not a sweep selection manifest")
    source = Path(str(manifest.get("source_file") or ""))
    if _looks_like_eval(path) or _looks_like_eval(source) or source.name != "test.jsonl":
        raise SelectionError(
            f"{path}: built from {source.name or 'an unknown file'}, not sft/test: sweep "
            "selection never uses the frozen eval"
        )
    return _read(path), manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cx_voice.eval.select_set")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="draw the selection set from a dataset's sft/test")
    b.add_argument("--test", type=Path, required=True)
    b.add_argument(
        "--dataset",
        required=True,
        help="dataset the file comes from: '<repo>@<40-hex commit> (<tag>)', e.g. "
        "'acme/cx-voice-data@0584…c048 (v3)' (eval select refuses a label with no commit)",
    )
    b.add_argument("--n", type=int, default=DEFAULT_N)
    b.add_argument("--seed", type=int, default=DEFAULT_SEED)
    cache = Path(os.environ.get("CXV_CACHE_DIR") or Path.home() / ".cache" / "cx-voice")
    b.add_argument("--out", type=Path, default=cache / "eval-select")
    b.add_argument(
        "--ai-written",
        action="store_true",
        help="keep rows whose reply Claude wrote (ADR-023); refused with --reference human",
    )
    args = parser.parse_args(argv)
    try:
        manifest = build(args.test, args.out, args.dataset, args.n, args.seed, args.ai_written)
    except SelectionError as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}))
        return EXIT_REFUSED
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
