"""``write_variants`` with the freeze index: every build row, two build directories [G.11]."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_variants import GOOD, abcd_pool, build, free_nc, make_cfg, md_conv

from cx_voice.common.rag_prompt import template_info
from cx_voice.data import eval_freeze as fz
from cx_voice.data.format import FrozenEvalError, split_of
from cx_voice.data.resplit import EVAL
from cx_voice.data.variants import VariantsResult, write_variants

EVAL_FILE = Path("grounded/eval/eval-grounded-v1.jsonl")


def make_result(extra: int = 0) -> VariantsResult:
    c = make_cfg(eval_=0.999)
    abcd = [x for x in abcd_pool(8, 20) if split_of(x, c.split) == EVAL]
    md = [md_conv(f"g{k}", GOOD, split=EVAL) for k in range(12 + extra)] + free_nc(3, split=EVAL)
    return build(md, abcd, c)


def ctx(
    tmp_path: Path,
    *,
    freeze_unscored: bool = False,
    replace: bool = False,
    run: str = "run1",
    logged: list[tuple[str, str]] | None = None,
) -> fz.FreezeContext:
    def log(path: str, text: str) -> None:
        if logged is not None:
            logged.append((path, text))

    return fz.FreezeContext(
        index=fz.FreezeIndex(tmp_path / "runs"),
        provenance=fz.Provenance("", "cfg", run, "a" * 40, False),
        freeze_unscored_eval=freeze_unscored,
        replace_provisional_eval=replace,
        log_artifact=log,
    )


def write(
    res: VariantsResult, out: Path, c: fz.FreezeContext, *, scored: bool = False, **kw: Any
) -> dict[str, Any]:
    return write_variants(res, out, 1, pilot=False, scored=scored, freeze=c, **kw)


def index_keys(tmp_path: Path) -> list[fz.FreezeKeyFile]:
    return fz.FreezeIndex(tmp_path / "runs").all_keys()


def test_unscored_without_flag_writes_no_eval_and_no_index(tmp_path: Path) -> None:
    notes: list[str] = []
    man = write(make_result(), tmp_path / "a", ctx(tmp_path), note=notes.append)
    assert not (tmp_path / "a" / EVAL_FILE).exists()
    assert man["files"].keys() == {
        "grounded/sft/train.jsonl",
        "grounded/sft/test.jsonl",
        "grounded/opsd/voice.jsonl",
    }
    assert man["skipped_files"] == {str(EVAL_FILE): "unscored_not_frozen"}
    assert man["provisional"] is None and man["eval_freeze"]["state"] == "skipped"
    assert any("unscored build" in n for n in notes)
    assert index_keys(tmp_path) == []


def test_unscored_with_flag_is_a_provisional_new_entry(tmp_path: Path) -> None:
    logged: list[tuple[str, str]] = []
    c = ctx(tmp_path, freeze_unscored=True, logged=logged)
    man = write(make_result(), tmp_path / "a", c)
    ef = man["eval_freeze"]
    info = template_info()
    assert man["provisional"] is True and man["scored"] is False
    assert ef["state"] == "new" and ef["provisional"] is True and ef["scored"] is False
    assert ef["template_id"] == info["id"] and ef["tag"] == "eval-grounded-v1"
    assert ef["sha256"] == man["files"][str(EVAL_FILE)]["sha256"]
    assert ef["mlflow_run_id"] == "run1" and ef["index"].endswith("eval-grounded-v1.json")
    (key,) = index_keys(tmp_path)
    assert key.current.build_dir == str((tmp_path / "a").resolve())
    assert [p for p, _ in logged] == ["eval_freeze/eval-grounded-v1.json"]  # logged to MLflow
    assert json.loads(logged[0][1])["entries"][0]["sha256"] == ef["sha256"]


def test_two_build_dirs_same_content_adopt_the_frozen_bytes(tmp_path: Path) -> None:
    res = make_result()
    a = write(res, tmp_path / "a", ctx(tmp_path, freeze_unscored=True))
    for item in res.eval_items:  # a retrieve re-run: new call times, same content
        if item.retrieval is not None:
            item.retrieval = item.retrieval.model_copy(update={"called_at": "2030-01-01T00:00:00"})
    logged: list[tuple[str, str]] = []
    b = write(res, tmp_path / "b", ctx(tmp_path, freeze_unscored=True, logged=logged))
    sha = a["files"][str(EVAL_FILE)]["sha256"]
    assert b["files"][str(EVAL_FILE)]["sha256"] == sha  # byte for byte, from the blob
    assert (tmp_path / "b" / EVAL_FILE).read_bytes() == (tmp_path / "a" / EVAL_FILE).read_bytes()
    assert b["eval_freeze"]["state"] == "adopted" and logged == []  # index unchanged, no log


def test_two_build_dirs_different_content_is_refused(tmp_path: Path) -> None:
    """The index enforces the freeze across directories (the dir name moves with the hash)."""
    write(make_result(), tmp_path / "a", ctx(tmp_path, freeze_unscored=True))
    with pytest.raises(FrozenEvalError, match="bump the eval version"):
        write(make_result(extra=1), tmp_path / "b", ctx(tmp_path, freeze_unscored=True))
    assert not (tmp_path / "b" / EVAL_FILE).exists()
    (key,) = index_keys(tmp_path)
    assert len(key.entries) == 1
    # a scored build without the flag is refused too and names it
    with pytest.raises(FrozenEvalError, match="--replace-provisional-eval"):
        write(make_result(extra=1), tmp_path / "c", ctx(tmp_path), scored=True)
    # with the flag it replaces the provisional freeze, in yet another directory
    man = write(
        make_result(extra=1), tmp_path / "d", ctx(tmp_path, replace=True, run="run2"), scored=True
    )
    assert man["eval_freeze"]["state"] == "replaced" and man["provisional"] is False
    assert man["eval_freeze"]["supersedes"]["mlflow_run_id"] == "run1"
    # and a final freeze is never replaced by a third content
    with pytest.raises(FrozenEvalError, match="never replaced"):
        write(make_result(extra=2), tmp_path / "e", ctx(tmp_path, replace=True), scored=True)


def test_another_template_for_the_same_e_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.7: the template id is half the key; a new template needs a new E."""
    from cx_voice.data import variants as vm

    write(make_result(), tmp_path / "a", ctx(tmp_path, freeze_unscored=True))
    info = dict(template_info())
    info["id"] = "provisional-last-user-v3"
    monkeypatch.setattr(vm, "template_info", lambda: info)
    with pytest.raises(FrozenEvalError, match="bump the eval version"):
        write(make_result(), tmp_path / "b", ctx(tmp_path, freeze_unscored=True))
    assert not (tmp_path / "b" / EVAL_FILE).exists()


def test_scored_same_content_stays_provisional_with_a_warning(tmp_path: Path) -> None:
    write(make_result(), tmp_path / "a", ctx(tmp_path, freeze_unscored=True))
    c = ctx(tmp_path)
    man = write(make_result(), tmp_path / "b", c, scored=True)
    assert man["provisional"] is True and man["eval_freeze"]["state"] == "adopted"
    assert "--replace-provisional-eval" in c.warnings[0]
    man = write(make_result(), tmp_path / "c", ctx(tmp_path, replace=True, run="run2"), scored=True)
    assert man["provisional"] is False and man["eval_freeze"]["state"] == "replaced"
    old, new = index_keys(tmp_path)[0].entries
    assert old.sha256 == new.sha256 and new.supersedes is not None


def test_partial_build_never_freezes(tmp_path: Path) -> None:
    c = ctx(tmp_path, freeze_unscored=True)
    man = write(make_result(), tmp_path / "a", c, scored=False, partial=True)
    assert man["scored"] is False and man["provisional"] is None
    assert man["skipped_files"] == {str(EVAL_FILE): "partial_not_frozen"}
    assert man["eval_freeze"]["state"] == "skipped" and index_keys(tmp_path) == []
    assert not (tmp_path / "a" / EVAL_FILE).exists()


def test_pilot_never_touches_the_index(tmp_path: Path) -> None:
    man = write_variants(
        make_result(), tmp_path / "a", 1, pilot=True, scored=True,
        freeze=ctx(tmp_path, freeze_unscored=True),
    )  # fmt: skip
    assert (tmp_path / "a" / EVAL_FILE).exists()
    assert man["eval_freeze"]["state"] == "pilot" and man["provisional"] is True
    assert not (tmp_path / "runs").exists()


def test_empty_eval_is_skipped_not_frozen(tmp_path: Path) -> None:
    res = make_result()
    res.eval_items.clear()
    man = write(res, tmp_path / "a", ctx(tmp_path, freeze_unscored=True), scored=True)
    assert man["skipped_files"] == {str(EVAL_FILE): "empty_eval_full_build"}
    assert man["eval_freeze"]["state"] == "skipped" and index_keys(tmp_path) == []


def test_unreadable_index_refuses_the_build(tmp_path: Path) -> None:
    c = ctx(tmp_path, freeze_unscored=True)
    write(make_result(), tmp_path / "a", c)
    key_path = next((tmp_path / "runs" / "freeze" / "grounded-eval").rglob("*.json"))
    key_path.write_text("{")
    with pytest.raises(fz.FreezeIndexError):
        write(make_result(), tmp_path / "b", ctx(tmp_path, freeze_unscored=True))
    assert not (tmp_path / "b" / EVAL_FILE).exists()


def test_build_dir_check_runs_before_any_index_write(tmp_path: Path) -> None:
    out = tmp_path / "a"
    (out / EVAL_FILE).parent.mkdir(parents=True)
    (out / EVAL_FILE).write_text('{"id": "other"}\n')
    with pytest.raises(FrozenEvalError):
        write(make_result(), out, ctx(tmp_path, freeze_unscored=True))
    assert index_keys(tmp_path) == []  # no entry for a file that was never written


def test_a_failed_artifact_log_only_warns(tmp_path: Path) -> None:
    def boom(path: str, text: str) -> None:
        raise RuntimeError("mlflow down")

    c = ctx(tmp_path, freeze_unscored=True)
    c.log_artifact = boom
    man = write(make_result(), tmp_path / "a", c)
    assert man["eval_freeze"]["state"] == "new" and len(index_keys(tmp_path)) == 1
    assert "eval_freeze artifact not logged" in c.warnings[0] and "run1" in c.warnings[0]


def test_without_a_context_the_legacy_behaviour_is_unchanged(tmp_path: Path) -> None:
    man = write_variants(make_result(), tmp_path / "a", 1, pilot=False, scored=False)
    assert (tmp_path / "a" / EVAL_FILE).exists()  # written, not frozen in an index
    assert man["eval_freeze"] is None and man["provisional"] is None


def test_a_freezing_build_without_an_mlflow_run_id_is_refused(tmp_path: Path) -> None:
    c = ctx(tmp_path, freeze_unscored=True, run="")
    with pytest.raises(fz.FreezeRefused, match="needs an MLflow run"):
        write(make_result(), tmp_path / "a", c)
    assert not (tmp_path / "runs").exists() or index_keys(tmp_path) == []


@pytest.mark.parametrize("case", ["new", "adopted"])
def test_same_content_other_bytes_in_the_build_dir_end_with_one_sha(
    case: str, tmp_path: Path
) -> None:
    """Only ``called_at`` differs: entry sha == file sha == manifest sha == eval_freeze sha."""
    import hashlib

    res = make_result()
    out = tmp_path / "b"
    first = write(res, tmp_path / "a", ctx(tmp_path, freeze_unscored=True))
    if case == "new":
        (tmp_path / "runs" / "freeze").rename(tmp_path / "gone")  # no entry yet
    old = (tmp_path / "a" / EVAL_FILE).read_bytes()
    (out / EVAL_FILE).parent.mkdir(parents=True)
    (out / EVAL_FILE).write_bytes(old.replace(b"2026-12-09T10:00:00", b"2031-01-01T00:00:00"))
    assert (out / EVAL_FILE).read_bytes() != old
    man = write(res, out, ctx(tmp_path, freeze_unscored=True))
    sha = hashlib.sha256((out / EVAL_FILE).read_bytes()).hexdigest()
    (key,) = index_keys(tmp_path)
    assert key.current.sha256 == sha == man["files"][str(EVAL_FILE)]["sha256"]
    assert man["eval_freeze"]["sha256"] == sha
    assert fz.FreezeIndex(tmp_path / "runs").read_blob(sha) == (out / EVAL_FILE).read_bytes()
    assert first["eval_freeze"]["state"] == "new"


def test_grounded_manifest_records_the_neutral_hash_and_rows_are_neutral(tmp_path: Path) -> None:
    """Grounded rows stay neutral (spec 2.6): the manifest hash is the neutral one, so
    ``check_student_system`` says "neutral" and a grounded model is served the neutral prompt."""
    from cx_voice.common.prompts import (
        check_student_system,
        neutral_system_sha256,
        student_system,
        student_system_sha256,
    )

    # train-split rows incl. abcd ones (abcd has a brand entry, yet grounded rows stay neutral)
    res = build([md_conv(f"t{k}", GOOD) for k in range(6)], abcd_pool(6, 6), make_cfg())
    assert res.sft_train and any(r.source == "abcd" for r in res.sft_train)
    man = write(res, tmp_path / "a", ctx(tmp_path))
    assert man["student_system_sha256"] == neutral_system_sha256()
    assert man["student_system_sha256"] != student_system_sha256()
    assert check_student_system(man["student_system_sha256"]) == "neutral"
    rows = [
        json.loads(ln)
        for f in (
            "grounded/sft/train.jsonl",
            "grounded/sft/test.jsonl",
            "grounded/opsd/voice.jsonl",
        )
        for ln in (tmp_path / "a" / f).read_text().splitlines()
    ]
    assert rows
    assert {r["messages"][0]["content"] for r in rows} == {student_system()}
