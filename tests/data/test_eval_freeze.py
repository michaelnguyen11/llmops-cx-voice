"""Freeze index: format, fail-closed reads, locked atomic writes, the build x index table [G.11]."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from cx_voice.data import eval_freeze as fz

T1, T2 = "provisional-last-user-v1", "provisional-last-user-v2"


def prov(run: str = "run1") -> fz.Provenance:
    return fz.Provenance("/build/a", "cfg123", run, "a" * 40, False)


def row(n: int, extra: str = "") -> bytes:
    return (json.dumps({"id": f"x:{n}{extra}", "retrieval": {"called_at": "t"}}) + "\n").encode()


def decide(
    idx: fz.FreezeIndex,
    data: bytes,
    *,
    template: str = T2,
    version: int = 2,
    scored: bool = False,
    freeze_unscored: bool = True,
    replace: bool = False,
    run: str = "run1",
    digest: str | None = None,
) -> fz.FreezePlan:
    with idx.transaction() as tx:
        plan = tx.decide(
            template_id=template,
            template_sha256="t" * 64,
            eval_version=version,
            data=data,
            content_digest=digest or fz.sha256_hex(data)[::-1],
            rows=1,
            scored=scored,
            freeze_unscored_eval=freeze_unscored,
            replace_provisional_eval=replace,
            provenance=prov(run),
        )
        tx.commit(plan)
    return plan


@pytest.fixture
def idx(tmp_path: Path) -> fz.FreezeIndex:
    return fz.FreezeIndex(tmp_path / "runs")


def key_of(idx: fz.FreezeIndex, template: str = T2, version: int = 2) -> fz.FreezeKeyFile:
    key = idx.key_for_eval(version)
    assert key is not None and key.template_id == template
    return key


# --- format ----------------------------------------------------------------------------------


def test_layout_and_key_file_format(idx: fz.FreezeIndex) -> None:
    data = row(1)
    plan = decide(idx, data)
    assert plan.state == "new"
    path = idx.key_path(T2, 2)
    assert path == idx.root / "grounded-eval" / T2 / "eval-grounded-v2.json"
    raw = json.loads(path.read_text())
    assert raw["format"] == "cx-voice/eval-freeze/v1" and raw["kind"] == "grounded"
    assert raw["tag"] == "eval-grounded-v2" and raw["path"] == fz.grounded_path(2)
    assert path.read_text() == json.dumps(raw, indent=2, sort_keys=True) + "\n"
    e = raw["entries"][0]
    assert e["provisional"] is True and e["scored"] is False and e["registered_by"] == "build"
    assert e["superseded_by"] is None and e["published"] == []
    assert (idx.root / "blobs" / f"{fz.sha256_hex(data)}.jsonl").read_bytes() == data
    assert (idx.root / ".lock").exists()


def test_unknown_format_unreadable_and_invalid_refuse_never_empty(idx: fz.FreezeIndex) -> None:
    decide(idx, row(1))
    path = idx.key_path(T2, 2)
    good = json.loads(path.read_text())
    bad_cases: list[Any] = [
        {**good, "format": "cx-voice/eval-freeze/v2"},
        {**good, "extra": 1},
        {**good, "entries": []},
        {**good, "tag": "eval-grounded-v9"},
        [1, 2],
    ]
    for case in bad_cases:
        path.write_text(json.dumps(case))
        with pytest.raises(fz.FreezeIndexError):
            idx.key_for_eval(2)
        with pytest.raises(fz.FreezeIndexError):
            fz.lookup(idx, "eval-grounded-v2.jsonl", "0" * 64)
    path.write_text("{not json")
    with pytest.raises(fz.FreezeIndexError):
        idx.all_keys()
    # an entry whose provisional flag disagrees with scored is invalid
    entry = dict(good["entries"][0], provisional=False)
    path.write_text(json.dumps({**good, "entries": [entry]}))
    with pytest.raises(fz.FreezeIndexError):
        idx.key_for_eval(2)


def test_two_current_entries_are_invalid(idx: fz.FreezeIndex) -> None:
    decide(idx, row(1))
    path = idx.key_path(T2, 2)
    raw = json.loads(path.read_text())
    raw["entries"].append(raw["entries"][0])
    path.write_text(json.dumps(raw))
    with pytest.raises(fz.FreezeIndexError, match="invalid"):
        idx.key_for_eval(2)


def test_missing_index_is_empty_but_blob_mismatch_refuses(idx: fz.FreezeIndex) -> None:
    assert idx.key_for_eval(1) is None and idx.all_keys() == []
    data = row(1)
    decide(idx, data)
    blob = idx.blob_path(fz.sha256_hex(data))
    blob.write_bytes(b"tampered\n")
    with pytest.raises(fz.FreezeIndexError, match="sha256"):
        idx.read_blob(fz.sha256_hex(data))
    with pytest.raises(fz.FreezeIndexError):
        idx.blob_state(fz.sha256_hex(data))
    blob.unlink()
    assert idx.blob_state(fz.sha256_hex(data)) == "missing"
    with pytest.raises(fz.FreezeIndexError):
        idx.read_blob(fz.sha256_hex(data))


def test_template_id_cannot_escape_the_directory(idx: fz.FreezeIndex) -> None:
    for bad in ("../x", "a/b", "", ".hidden"):
        with pytest.raises(fz.FreezeIndexError):
            idx.key_path(bad, 1)


# --- the build x index table -----------------------------------------------------------------


def test_new_unscored_is_provisional_and_new_scored_is_final(idx: fz.FreezeIndex) -> None:
    decide(idx, row(1), version=1, template=T1)
    e = key_of(idx, T1, 1).current
    assert (e.scored, e.provisional) == (False, True)
    decide(idx, row(1), version=3, scored=True, freeze_unscored=False)
    e = key_of(idx, T2, 3).current
    assert (e.scored, e.provisional) == (True, False)


def test_unscored_row_with_an_entry(idx: fz.FreezeIndex) -> None:
    a = row(1)
    decide(idx, a)
    again = decide(idx, row(1) + b"", digest=fz.sha256_hex(a)[::-1])  # same content
    assert again.state == "adopted" and not again.changed and again.data == a
    with pytest.raises(fz.FreezeConflict, match="bump the eval version"):
        decide(idx, row(2))  # different: an unscored build never replaces
    # a FINAL entry is adopted by an unscored same-content build, never replaced
    decide(idx, a, version=5, scored=True, freeze_unscored=False)
    same = decide(idx, a, version=5, scored=False, digest=fz.sha256_hex(a)[::-1])
    assert same.state == "adopted" and key_of(idx, T2, 5).current.provisional is False


def test_scored_with_final_entry(idx: fz.FreezeIndex) -> None:
    a = row(1)
    decide(idx, a, scored=True, freeze_unscored=False)
    same = decide(idx, a, scored=True, freeze_unscored=False, digest=fz.sha256_hex(a)[::-1])
    assert same.state == "adopted" and same.data == a
    for replace in (False, True):  # a final freeze is never replaced, flag or not
        with pytest.raises(fz.FreezeConflict, match="final freeze is never replaced.*bump"):
            decide(idx, row(2), scored=True, freeze_unscored=False, replace=replace)


def test_scored_over_provisional_needs_the_flag(idx: fz.FreezeIndex) -> None:
    a, b = row(1), row(2)
    decide(idx, a)
    digest_a = fz.sha256_hex(a)[::-1]
    # same content without the flag: adopted, stays provisional, warning names the flag
    adopted = decide(idx, a, scored=True, freeze_unscored=False, digest=digest_a)
    assert adopted.state == "adopted" and not adopted.changed
    assert "--replace-provisional-eval" in adopted.warnings[0]
    assert key_of(idx).current.provisional is True
    # different content without the flag: refused, names the flag and a new E
    with pytest.raises(fz.FreezeConflict, match="--replace-provisional-eval.*bump the eval"):
        decide(idx, b, scored=True, freeze_unscored=False)
    # with the flag: new final entry, supersedes the provisional one
    done = decide(idx, b, scored=True, freeze_unscored=False, replace=True, run="run2")
    assert done.state == "replaced"
    key = key_of(idx)
    old, new = key.entries
    assert new.sha256 == fz.sha256_hex(b) and new.provisional is False
    assert new.supersedes is not None and new.supersedes.sha256 == old.sha256
    assert new.supersedes.mlflow_run_id == "run1"
    assert old.superseded_by is not None and old.superseded_by.sha256 == new.sha256
    assert old.superseded_by.mlflow_run_id == "run2" and key.current is new


def test_replace_with_same_content_keeps_the_frozen_bytes(idx: fz.FreezeIndex) -> None:
    a = row(1)
    decide(idx, a)
    again = row(1, "") + b""
    done = decide(
        idx, again, scored=True, freeze_unscored=False, replace=True,
        digest=fz.sha256_hex(a)[::-1],
    )  # fmt: skip
    old, new = key_of(idx).entries
    assert done.state == "replaced" and new.sha256 == old.sha256 and done.data == a
    assert new.provisional is False and old.provisional is True and old.superseded_by is not None
    # lookup: the current (final) entry wins over the superseded one with the same sha256
    assert fz.lookup(idx, "eval-grounded-v2.jsonl", old.sha256).status == "final"


def test_replace_flag_without_entry_or_with_final_has_no_effect(idx: fz.FreezeIndex) -> None:
    a = row(1)
    first = decide(idx, a, scored=True, freeze_unscored=False, replace=True)
    assert first.state == "new"
    again = decide(
        idx, a, scored=True, freeze_unscored=False, replace=True, digest=fz.sha256_hex(a)[::-1]
    )
    assert again.state == "adopted" and len(key_of(idx).entries) == 1


def test_unscored_without_the_flag_never_reaches_the_index(idx: fz.FreezeIndex) -> None:
    with idx.transaction() as tx, pytest.raises(ValueError):
        tx.decide(
            template_id=T2, template_sha256="t" * 64, eval_version=2, data=row(1),
            content_digest="d", rows=1, scored=False, freeze_unscored_eval=False,
            replace_provisional_eval=False, provenance=prov(),
        )  # fmt: skip
    assert idx.all_keys() == []


# --- one E, one template; builds in different directories ------------------------------------


def test_e_belongs_to_one_template(idx: fz.FreezeIndex) -> None:
    decide(idx, row(1), template=T1, version=1)
    with pytest.raises(fz.FreezeConflict, match=r"new template needs a new E.*bump the eval"):
        decide(idx, row(1), template=T2, version=1)  # even with identical bytes
    with pytest.raises(fz.FreezeConflict, match="bump the eval version"):
        decide(idx, row(9), template=T2, version=1, scored=True, replace=True)
    assert [k.template_id for k in idx.all_keys()] == [T1]
    decide(idx, row(1), template=T2, version=2)  # a new E for the new template is fine


def test_same_key_two_build_dirs_different_content_is_refused(idx: fz.FreezeIndex) -> None:
    """The index, not the build directory, enforces the freeze (build dirs move with the hash)."""
    a, b = row(1), row(2)
    decide(idx, a)  # build in dir A (provenance names it)
    with pytest.raises(fz.FreezeConflict, match="bump the eval version"):
        decide(idx, b)  # dir B, different content: refused
    # unless the rules allow it: a scored build with --replace-provisional-eval
    done = decide(idx, b, scored=True, freeze_unscored=False, replace=True)
    assert done.state == "replaced"


def test_blob_and_entry_survive_a_second_directory(idx: fz.FreezeIndex) -> None:
    a = row(1)
    decide(idx, a)
    adopted = decide(idx, row(1), digest=fz.sha256_hex(a)[::-1])
    assert adopted.data == a  # bytes come from the blob, whatever the new build wrote


# --- writes ----------------------------------------------------------------------------------


def test_failed_replace_leaves_the_old_key_file(
    idx: fz.FreezeIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    decide(idx, row(1))
    path = idx.key_path(T2, 2)
    before = path.read_text()

    def boom(src: str, dst: str) -> None:
        raise OSError("crash")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        decide(idx, row(2), scored=True, freeze_unscored=False, replace=True)
    monkeypatch.undo()
    assert path.read_text() == before  # the old file, never a mix
    assert idx.key_for_eval(2) is not None
    assert not list(path.parent.glob("*.tmp"))  # temp file cleaned on a failure


def test_orphan_blob_and_temp_files_are_harmless(idx: fz.FreezeIndex) -> None:
    decide(idx, row(1))
    (idx.root / "blobs" / ("f" * 64 + ".jsonl")).write_bytes(b"orphan")
    (idx.key_path(T2, 2).parent / ".eval-grounded-v2.json.x.tmp").write_text("{")
    assert key_of(idx).current.rows == 1 and len(idx.all_keys()) == 1


def test_lock_serialises_writers(idx: fz.FreezeIndex) -> None:
    order: list[str] = []
    ready = threading.Event()

    def first() -> None:
        with idx.transaction():
            order.append("a-in")
            ready.set()
            threading.Event().wait(0.3)
            order.append("a-out")

    t = threading.Thread(target=first)
    t.start()
    ready.wait()
    with idx.transaction():
        order.append("b-in")
    t.join()
    assert order == ["a-in", "a-out", "b-in"]


# --- lookup ----------------------------------------------------------------------------------


def test_lookup_is_per_key_and_by_file_name(idx: fz.FreezeIndex) -> None:
    a = row(1)
    decide(idx, a, version=1, template=T1)
    sha = fz.sha256_hex(a)
    assert fz.lookup(idx, "eval-grounded-v1.jsonl", sha).status == "provisional"
    # identical bytes under another E, or another name: unregistered
    assert fz.lookup(idx, "eval-grounded-v2.jsonl", sha).status == "unregistered"
    assert fz.lookup(idx, "eval.jsonl", sha).status == "unregistered"
    assert fz.lookup(idx, "eval-grounded-v1.jsonl", "0" * 64).status == "unregistered"
    decide(idx, row(2), version=1, template=T1, scored=True, freeze_unscored=False, replace=True)
    assert fz.lookup(idx, "eval-grounded-v1.jsonl", sha).status == "superseded"
    got = fz.lookup(idx, "eval-grounded-v1.jsonl", fz.sha256_hex(row(2)))
    assert got.status == "final" and got.as_dict()["template_id"] == T1
    assert got.as_dict()["mlflow_run_id"] == "run1"


def test_record_published_is_idempotent_and_matches_superseded(idx: fz.FreezeIndex) -> None:
    a = row(1)
    decide(idx, a)
    ref = fz.PublishedRef(repo="o/r", version="v1", revision="r" * 40, tagged=False)
    with idx.transaction() as tx:
        path, key = tx.record_published(T2, 2, fz.sha256_hex(a), ref)
        again, _ = tx.record_published(T2, 2, fz.sha256_hex(a), ref)
        moved, key2 = tx.record_published(
            T2, 2, fz.sha256_hex(a), ref.model_copy(update={"tagged": True})
        )
        with pytest.raises(fz.FreezeIndexError):
            tx.record_published(T2, 2, "0" * 64, ref)
    assert path is not None and again is None and moved is not None
    assert len(key2.current.published) == 1 and key2.current.published[0].tagged is True
    # replace; the superseded provisional entry still matches its sha when it is the only one
    decide(idx, row(2), scored=True, freeze_unscored=False, replace=True)
    with idx.transaction() as tx:
        _, key3 = tx.record_published(
            T2, 2, fz.sha256_hex(a), ref.model_copy(update={"version": "v2"})
        )
    assert [p.version for p in key3.entries[0].published] == ["v1", "v2"]
    assert key3.current.published == []
