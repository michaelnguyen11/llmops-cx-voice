"""Grounded publish, approve and the freeze commands (task G.11). Fake Hub, real sqlite MLflow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from build_helpers import StubJudge, build_result, patch_loaders
from test_freeze_variants import ctx, make_result
from test_publish import GIT, REPO, FakeHub
from test_variants import make_cfg

from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker
from cx_voice.data import eval_freeze as fz
from cx_voice.data import freeze_ops
from cx_voice.data import publish as pub
from cx_voice.data.build import BuildResult
from cx_voice.data.publish import EvalFrozenError, PublishRefused
from cx_voice.data.variants import write_variants

EVAL_G = "grounded/eval/eval-grounded-v1.jsonl"
GROUNDED_FILES = {
    "grounded/sft/train.jsonl",
    "grounded/sft/test.jsonl",
    "grounded/opsd/voice.jsonl",
    EVAL_G,
    "grounded/manifest.json",
}


@pytest.fixture(autouse=True)
def _fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


@pytest.fixture
def built(tmp_path: Path) -> BuildResult:
    return build_result(tmp_path / "out", StubJudge())


@pytest.fixture
def index(tmp_path: Path) -> fz.FreezeIndex:
    return fz.FreezeIndex(tmp_path / "runs")


def make_grounded(
    res: BuildResult,
    tmp_path: Path,
    *,
    scored: bool = True,
    replace: bool = False,
    run: str = "run1",
    partial: bool = False,
    extra: int = 0,
) -> dict[str, Any]:
    """Write the grounded files into the plain build and add its ``build.grounded`` summary."""
    c = ctx(tmp_path, freeze_unscored=not scored, replace=replace, run=run)
    gm = write_variants(
        make_result(extra), res.out_dir, 1, pilot=False, scored=scored, freeze=c, partial=partial
    )
    keys = ("template", "files", "skipped_files", "provisional", "eval_freeze")
    res.manifest["build"]["grounded"] = {"variants": {k: gm[k] for k in keys}}
    return gm


def run_pub(
    hub: FakeHub,
    tracker: Tracker,
    res: BuildResult,
    index: fz.FreezeIndex | None,
    **kw: Any,
) -> pub.Published:
    return pub.publish(
        hub,
        tracker,
        make_cfg(),
        res,
        git=GIT,
        freeze_index=index,
        **kw,  # type: ignore[arg-type]
    )


def key_of(index: fz.FreezeIndex) -> fz.FreezeKeyFile:
    key = index.key_for_eval(1)
    assert key is not None
    return key


# --- publish: final --------------------------------------------------------------------------


def test_final_publish_uploads_grounded_files_and_tags_in_order(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    hub = FakeHub()
    done = run_pub(hub, tracker, built, index)
    assert hub.events == ["eval-grounded-v1", "eval-v1", "v1"]
    assert set(hub.uploads[0]["files"]) >= GROUNDED_FILES
    assert set(hub.uploads[0]["allow"]) == {*built.manifest["files"], *GROUNDED_FILES} | {
        "manifest.json",
        "README.md",
    }
    assert done.eval_state == "new" and done.grounded_eval_state == "new"
    assert done.grounded_provisional is False and done.warnings == ()
    (ref,) = key_of(index).current.published
    assert (ref.repo, ref.version, ref.revision, ref.tagged) == (REPO, "v1", done.revision, True)
    run = tracker.client.get_run(done.run_id)
    assert run.data.tags["cxv.eval_provisional"] == "false"
    assert run.data.tags["eval_state"] == "new" and "plain_eval_state" not in run.data.tags
    arts = {a.path for a in tracker.client.list_artifacts(done.run_id, "eval_freeze")}
    assert arts == {"eval_freeze/eval-grounded-v1.json"}
    hub_manifest = json.loads(hub.files[(done.revision, "grounded/manifest.json")])
    assert hub_manifest["eval_freeze"]["hub_tagged"] is True
    plain = json.loads(hub.files[(done.revision, "manifest.json")])
    assert plain["build"]["grounded"]["variants"]["eval_freeze"]["hub_tagged"] is True
    card = hub.files[(done.revision, "README.md")].decode()
    assert "is frozen and tagged `eval-grounded-v1`" in card
    assert "PROVISIONAL GROUNDED EVAL" not in card
    assert "grounded eval: final" in card and "Freeze history for" in card


def test_files_are_checked_against_their_manifest_before_any_write(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    (built.out_dir / "grounded/sft/train.jsonl").write_text("changed\n")
    hub = FakeHub()
    with pytest.raises(PublishRefused, match="changed after the build"):
        run_pub(hub, tracker, built, index)
    assert hub.uploads == [] and hub.tags == {}


@pytest.mark.parametrize("which", ["sft/dev.jsonl", "grounded/sft/dev.jsonl"])
def test_pre_1_6_paths_are_refused(
    which: str, tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    if which.startswith("grounded"):
        gm = make_grounded(built, tmp_path)
        data = json.loads((built.out_dir / "grounded/manifest.json").read_text())
        data["files"][which] = gm["files"]["grounded/sft/test.jsonl"]
        (built.out_dir / "grounded/manifest.json").write_text(json.dumps(data))
        built.manifest["build"]["grounded"]["variants"]["files"][which] = data["files"][which]
    else:
        built.manifest["files"][which] = built.manifest["files"]["sft/test.jsonl"]
    hub = FakeHub()
    with pytest.raises(PublishRefused, match="before task 1.6"):
        run_pub(hub, tracker, built, index)
    assert hub.uploads == []


def test_plain_publish_is_unchanged(tracker: Tracker, built: BuildResult) -> None:
    """No grounded block: no grounded files, tags, run tags, params or card section."""
    hub = FakeHub()
    done = pub.publish(hub, tracker, make_cfg(), built, git=GIT)  # type: ignore[arg-type]
    assert hub.events == ["eval-v1", "v1"]
    assert set(hub.uploads[0]["allow"]) == {*built.manifest["files"], "manifest.json", "README.md"}
    assert done.eval_state == "new" and done.grounded_eval_state is None and done.warnings == ()
    run = tracker.client.get_run(done.run_id)
    assert "cxv.eval_provisional" not in run.data.tags and "plain_eval_state" not in run.data.tags
    assert "card_notes" not in run.data.params
    card = hub.files[(done.revision, "README.md")].decode()
    assert "Grounded files" not in card and "grounded eval" not in card.lower()
    assert "card_notes" not in json.loads(hub.files[(done.revision, "manifest.json")])["build"]


# --- publish: the freeze rules ---------------------------------------------------------------


def test_the_file_must_be_the_current_entry_of_its_key(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    gm = make_grounded(built, tmp_path)
    hub = FakeHub()
    with pytest.raises(PublishRefused, match="no freeze index"):
        run_pub(hub, tracker, built, None)
    # an index that holds other bytes under this key: not the current entry
    path = index.key_path(key_of(index).template_id, 1)
    raw = json.loads(path.read_text())
    raw["entries"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(raw))
    with pytest.raises(PublishRefused, match="not the current freeze"):
        run_pub(hub, tracker, built, index)
    # another key holding the same bytes never counts
    raw["entries"][0]["sha256"] = gm["files"][EVAL_G]["sha256"]
    other = path.parent.parent / "other-template" / "eval-grounded-v7.json"
    other.parent.mkdir()
    moved = {**raw, "template_id": "other-template", "eval_version": 7}
    moved.update(tag="eval-grounded-v7", path=fz.grounded_path(7))
    other.write_text(json.dumps(moved))
    path.unlink()
    with pytest.raises(PublishRefused, match="not the current freeze"):
        run_pub(hub, tracker, built, index)
    assert hub.uploads == []


def test_a_superseded_entry_does_not_count(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path, scored=False)
    old_sha = key_of(index).current.sha256
    # a later scored build replaces it; the file in THIS build dir is still the old bytes
    make_grounded(
        build_result(tmp_path / "other", StubJudge()), tmp_path, replace=True, extra=1, run="run2"
    )
    assert key_of(index).entries[0].sha256 == old_sha and key_of(index).current.sha256 != old_sha
    hub = FakeHub()
    with pytest.raises(PublishRefused, match=r"status: superseded"):
        run_pub(hub, tracker, built, index, allow_provisional=True)
    assert hub.uploads == []


def test_grounded_tag_with_another_sha_is_frozen(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    hub = FakeHub()
    hub.tags["eval-grounded-v1"] = "e" * 40
    hub.files[("e" * 40, EVAL_G)] = b"other\n"
    with pytest.raises(EvalFrozenError, match="eval-grounded-v1 is frozen"):
        run_pub(hub, tracker, built, index)
    assert hub.uploads == []


def test_identical_grounded_tag_is_not_retagged(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    hub = FakeHub()
    hub.tags["eval-grounded-v1"] = "e" * 40
    hub.files[("e" * 40, EVAL_G)] = (built.out_dir / EVAL_G).read_bytes()
    done = run_pub(hub, tracker, built, index)
    assert done.grounded_eval_state == "identical" and hub.events == ["eval-v1", "v1"]
    assert hub.tags["eval-grounded-v1"] == "e" * 40
    assert key_of(index).current.published[0].tagged is True  # the tag holds this sha256


# --- publish: provisional --------------------------------------------------------------------


@pytest.fixture
def provisional(tmp_path: Path, built: BuildResult, index: fz.FreezeIndex) -> BuildResult:
    make_grounded(built, tmp_path, scored=False)
    return built


def test_provisional_is_refused_without_the_flag(
    tracker: Tracker, provisional: BuildResult, index: fz.FreezeIndex
) -> None:
    hub = FakeHub()
    with pytest.raises(PublishRefused, match="--allow-provisional"):
        run_pub(hub, tracker, provisional, index)
    assert hub.uploads == [] and hub.tags == {}


def test_provisional_with_the_flag_creates_no_eval_tag(
    tracker: Tracker, provisional: BuildResult, index: fz.FreezeIndex
) -> None:
    hub = FakeHub()
    done = run_pub(hub, tracker, provisional, index, allow_provisional=True)
    assert hub.events == ["v1"]  # neither eval-grounded-v1 nor eval-v1 (decisions 8 and 13)
    assert EVAL_G in hub.uploads[0]["files"] and "eval/eval-v1.jsonl" in hub.uploads[0]["files"]
    assert done.eval_state == "untagged_provisional" and done.plain_eval_state == "new"
    assert done.grounded_eval_state == "untagged_provisional" and done.grounded_provisional
    run = tracker.client.get_run(done.run_id)
    assert run.data.tags["eval_state"] == "untagged_provisional"
    assert run.data.tags["plain_eval_state"] == "new"
    assert run.data.tags["cxv.eval_provisional"] == "true"
    (ref,) = key_of(index).current.published
    assert ref.tagged is False and ref.version == "v1"
    card = hub.files[(done.revision, "README.md")].decode()
    lines = card.splitlines()
    banner = next(n for n, ln in enumerate(lines) if "PROVISIONAL GROUNDED EVAL" in ln)
    assert lines[banner].startswith("> **") and banner < lines.index("# CX Voice data v1")
    assert "grounded eval: PROVISIONAL" in card and "cannot be approved" in card
    assert "Neither `eval-grounded-v1` nor `eval-v1` is tagged by this version" in card
    assert "NOT tagged `eval-v1`" in card
    plain = json.loads(hub.files[(done.revision, "manifest.json")])
    assert plain["build"]["grounded"]["variants"]["eval_freeze"]["hub_tagged"] is False


def test_provisional_still_checks_the_plain_eval(
    tracker: Tracker, provisional: BuildResult, index: fz.FreezeIndex
) -> None:
    hub = FakeHub()
    hub.tags["eval-v1"] = "f" * 40
    hub.files[("f" * 40, "eval/eval-v1.jsonl")] = b"other\n"
    with pytest.raises(EvalFrozenError, match="eval-v1 is frozen"):
        run_pub(hub, tracker, provisional, index, allow_provisional=True)
    assert hub.uploads == []
    hub.files[("f" * 40, "eval/eval-v1.jsonl")] = (
        provisional.out_dir / "eval/eval-v1.jsonl"
    ).read_bytes()
    done = run_pub(hub, tracker, provisional, index, allow_provisional=True)
    assert done.eval_state == "untagged_provisional" and done.plain_eval_state == "identical"
    assert hub.tags["eval-v1"] == "f" * 40 and "eval-grounded-v1" not in hub.tags


def test_a_hub_tag_on_a_provisional_entry_is_an_inconsistency(
    tracker: Tracker, provisional: BuildResult, index: fz.FreezeIndex
) -> None:
    hub = FakeHub()
    hub.tags["eval-grounded-v1"] = "e" * 40
    hub.files[("e" * 40, EVAL_G)] = (provisional.out_dir / EVAL_G).read_bytes()
    with pytest.raises(PublishRefused, match="changed by hand"):
        run_pub(hub, tracker, provisional, index, allow_provisional=True)
    assert hub.uploads == []


def test_replace_then_final_publish_after_a_provisional_one(
    tmp_path: Path, tracker: Tracker, provisional: BuildResult, index: fz.FreezeIndex
) -> None:
    """The point of decision 13: a provisional publish leaves the tags free for the final one."""
    hub = FakeHub()
    run_pub(hub, tracker, provisional, index, allow_provisional=True)
    final = build_result(tmp_path / "final", StubJudge())
    make_grounded(final, tmp_path, replace=True, extra=1, run="run2")
    done = run_pub(hub, tracker, final, index)
    assert hub.events == ["v1", "eval-grounded-v1", "eval-v1", "v2"]
    old, new = key_of(index).entries
    assert [p.version for p in old.published] == ["v1"] and old.published[0].tagged is False
    assert [p.version for p in new.published] == ["v2"] and done.version == "v2"
    card = hub.files[(done.revision, "README.md")].decode()
    assert card.count("(current)") == 1 and "run2" in card and "run1" in card  # history of the key


# --- publish: failures after the push --------------------------------------------------------


def test_a_failed_published_write_warns_and_names_mark_published(
    tmp_path: Path,
    tracker: Tracker,
    built: BuildResult,
    index: fz.FreezeIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_grounded(built, tmp_path)

    def boom(*a: Any, **k: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(fz.FreezeTransaction, "record_published", boom)
    hub = FakeHub()
    done = run_pub(hub, tracker, built, index)
    assert hub.tags["v1"] == done.revision  # the push and the tags stand
    assert "cxv data freeze mark-published v1" in done.warnings[0]
    assert key_of(index).current.published == []


def test_a_failed_artifact_log_only_warns(
    tmp_path: Path,
    tracker: Tracker,
    built: BuildResult,
    index: fz.FreezeIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_grounded(built, tmp_path)
    real = tracker.log_text

    def flaky(run_id: str, text: str, artifact_file: str) -> None:
        if artifact_file.startswith("eval_freeze/"):
            raise RuntimeError("mlflow")
        real(run_id, text, artifact_file)

    monkeypatch.setattr(tracker, "log_text", flaky)
    done = run_pub(FakeHub(), tracker, built, index)
    assert "eval_freeze artifact not logged" in done.warnings[0]
    assert len(key_of(index).current.published) == 1


# --- partial ---------------------------------------------------------------------------------


def test_partial_grounded_build_publishes_without_any_eval(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path, scored=False, partial=True)
    built.partial = True
    hub = FakeHub()
    done = run_pub(hub, tracker, built, index)
    files = set(hub.uploads[0]["files"])
    assert not any("eval" in f.split("/")[:-1] for f in files)
    assert "grounded/sft/train.jsonl" in files and "grounded/manifest.json" in files
    assert hub.events == ["v1"] and done.grounded_eval_state is None
    hub_gm = json.loads(hub.files[(done.revision, "grounded/manifest.json")])
    assert "grounded/eval" not in json.dumps(hub_gm["files"]) and hub_gm["scored"] is False
    assert fz.FreezeIndex(tmp_path / "runs").all_keys() == []


# --- card notes ------------------------------------------------------------------------------


def test_card_notes_sit_under_the_banner_and_are_recorded(
    tracker: Tracker, built: BuildResult
) -> None:
    built.partial = True
    hub = FakeHub()
    notes = ["The full scored release will be v3.", "Second   note\nwith a break."]
    done = pub.publish(hub, tracker, make_cfg(), built, git=GIT, card_notes=notes)  # type: ignore[arg-type]
    card = hub.files[(done.revision, "README.md")].decode().splitlines()
    head = card.index("# CX Voice data v1")  # banner, then one line per note, above the title
    assert card[head - 6].startswith("> **PARTIAL") and card[head - 5] == ""
    assert card[head - 4] == "The full scored release will be v3."
    assert card[head - 2] == "Second note with a break."
    manifest = json.loads(hub.files[(done.revision, "manifest.json")])
    assert manifest["build"]["card_notes"] == [
        "The full scored release will be v3.",
        "Second note with a break.",
    ]
    params = tracker.client.get_run(done.run_id).data.params
    assert json.loads(params["card_notes"]) == manifest["build"]["card_notes"]


def test_card_notes_without_a_banner_come_first(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    done = pub.publish(hub, tracker, make_cfg(), built, git=GIT, card_notes=["Note."])  # type: ignore[arg-type]
    lines = hub.files[(done.revision, "README.md")].decode().splitlines()
    head = lines.index("# CX Voice data v1")
    assert lines[head - 2] == "Note." and lines[head - 1] == ""
    assert not any(ln.startswith("> **") for ln in lines[:head])


# --- approve ---------------------------------------------------------------------------------


def test_approve_grounded_needs_a_final_grounded_eval(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    hub = FakeHub()
    run_pub(hub, tracker, built, index)
    assert pub.approve(hub, tracker, REPO, "v1").version == "v1"  # type: ignore[arg-type]


def test_approve_refuses_a_provisional_grounded_version_without_override(
    tracker: Tracker, provisional: BuildResult, index: fz.FreezeIndex
) -> None:
    hub = FakeHub()
    run_pub(hub, tracker, provisional, index, allow_provisional=True)
    for allow in (False, True):  # --allow-unscored does not apply
        with pytest.raises(PublishRefused, match="no final grounded eval"):
            pub.approve(hub, tracker, REPO, "v1", allow_unscored=allow)  # type: ignore[arg-type]
    assert "v1-approved" not in hub.tags


def _edit_hub_manifest(hub: FakeHub, version: str, edit: Any) -> None:
    rev = hub.tags[version]
    data = json.loads(hub.files[(rev, "manifest.json")])
    edit(data["build"]["grounded"])
    hub.files[(rev, "manifest.json")] = json.dumps(data).encode()


@pytest.mark.parametrize(
    "edit",
    [
        lambda g: g.pop("variants"),
        lambda g: g.update(variants="oops"),
        lambda g: g["variants"]["files"].pop(EVAL_G),
        lambda g: g["variants"].pop("eval_freeze"),
        lambda g: g["variants"]["eval_freeze"].update(provisional=None),
        lambda g: g["variants"]["eval_freeze"].update(provisional="false"),
        lambda g: g["variants"]["eval_freeze"].update(provisional=True),
        lambda g: g["variants"].update(files=[EVAL_G]),
    ],
)
def test_approve_fails_closed_on_missing_or_ill_typed_grounded_fields(
    edit: Any, tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    hub = FakeHub()
    run_pub(hub, tracker, built, index)
    _edit_hub_manifest(hub, "v1", edit)
    with pytest.raises(PublishRefused, match="no final grounded eval"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]


@pytest.mark.parametrize("skip", ["unscored_not_frozen", "empty"])
def test_approve_refuses_a_grounded_version_without_a_grounded_eval(
    skip: str, tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    if skip == "unscored_not_frozen":
        res = make_result()
        c = ctx(tmp_path)  # unscored, no --freeze-unscored-eval: no eval file
        gm = write_variants(res, built.out_dir, 1, pilot=False, scored=False, freeze=c)
    elif skip == "empty":
        res = make_result()
        res.eval_items.clear()
        gm = write_variants(res, built.out_dir, 1, pilot=False, scored=True, freeze=ctx(tmp_path))
    else:  # train labels only (--label-splits train): no eval items, no grounded eval file
        res = make_result()
        res.eval_items.clear()
        gm = write_variants(res, built.out_dir, 1, pilot=False, scored=True, freeze=ctx(tmp_path))
    keys = ("template", "files", "skipped_files", "provisional", "eval_freeze")
    built.manifest["build"]["grounded"] = {"variants": {k: gm[k] for k in keys}}
    hub = FakeHub()
    run_pub(hub, tracker, built, index)
    with pytest.raises(PublishRefused, match="no final grounded eval"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]


def test_approve_refuses_when_the_build_run_says_provisional(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    hub = FakeHub()
    done = run_pub(hub, tracker, built, index)
    tracker.set_tags(done.run_id, {"cxv.eval_provisional": "true"})
    with pytest.raises(PublishRefused, match="cxv.eval_provisional=true"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]


# --- mark-published --------------------------------------------------------------------------


def _clear_published(index: fz.FreezeIndex) -> None:
    path = index.key_path(key_of(index).template_id, 1)
    raw = json.loads(path.read_text())
    raw["entries"][-1]["published"] = []
    path.write_text(json.dumps(raw))


def test_mark_published_records_a_lost_write(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    make_grounded(built, tmp_path)
    hub = FakeHub()
    done = run_pub(hub, tracker, built, index)
    _clear_published(index)
    out = freeze_ops.mark_published(hub, tracker, index, REPO, "v1")  # type: ignore[arg-type]
    assert out["tagged"] is True and out["revision"] == done.revision and out["run_id"]
    assert out["index_written"] is True and out["warnings"] == []
    (ref,) = key_of(index).current.published
    assert (ref.version, ref.revision, ref.tagged) == ("v1", done.revision, True)
    again = freeze_ops.mark_published(hub, tracker, index, REPO, "v1")  # type: ignore[arg-type]
    assert again["index_written"] is False  # idempotent on (repo, version)
    assert len(key_of(index).current.published) == 1
    arts = {a.path for a in tracker.client.list_artifacts(done.run_id, "eval_freeze")}
    assert arts == {"eval_freeze/eval-grounded-v1.json"}  # the one run, overwritten


def test_mark_published_provisional_is_untagged_and_superseded_entries_match(
    tmp_path: Path, tracker: Tracker, provisional: BuildResult, index: fz.FreezeIndex
) -> None:
    hub = FakeHub()
    run_pub(hub, tracker, provisional, index, allow_provisional=True)
    _clear_published(index)
    final = build_result(tmp_path / "final", StubJudge())
    make_grounded(final, tmp_path, replace=True, extra=1, run="run2")  # supersedes the entry
    out = freeze_ops.mark_published(hub, tracker, index, REPO, "v1")  # type: ignore[arg-type]
    assert out["tagged"] is False
    old, new = key_of(index).entries
    assert [p.version for p in old.published] == ["v1"] and new.published == []


@pytest.mark.parametrize("case", ["no_version", "plain", "no_eval", "no_entry", "wrong_key"])
def test_mark_published_refusals(
    case: str, tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    hub = FakeHub()
    if case == "plain":
        pub.publish(hub, tracker, make_cfg(), built, git=GIT)  # type: ignore[arg-type]
    elif case != "no_version":
        make_grounded(built, tmp_path)
        run_pub(hub, tracker, built, index)
    if case == "no_eval":
        _edit_hub_manifest(hub, "v1", lambda g: g["variants"]["files"].pop(EVAL_G))
    if case == "no_entry":
        _edit_hub_manifest(
            hub, "v1", lambda g: g["variants"]["eval_freeze"].update(sha256="0" * 64)
        )
    if case == "wrong_key":
        _edit_hub_manifest(
            hub, "v1", lambda g: g["variants"]["eval_freeze"].update(template_id="x")
        )
    with pytest.raises((PublishRefused, fz.FreezeRefused)):
        freeze_ops.mark_published(hub, tracker, index, REPO, "v1")  # type: ignore[arg-type]


def test_mark_published_exit_codes_through_the_command(
    settings: Settings, tmp_path: Path, tracker: Tracker
) -> None:
    from build_helpers import write_config

    code, payload = freeze_ops.run_mark_published(
        settings,
        "v9",
        write_config(tmp_path),
        hub=FakeHub(),
        tracker=tracker,  # type: ignore[arg-type]
    )
    assert code == 3 and payload["status"] == "refused" and "no tag v9" in payload["error"]


# --- register (migration) --------------------------------------------------------------------


def _finished_build_run(
    tracker: Tracker, built: BuildResult, *, listed_sha: str | None, tags: bool = True
) -> str:
    run_id = tracker.create_child_run("data-build-test")
    if tags:
        tracker.set_tags(
            run_id,
            {"cxv.git_sha": "b" * 40, "cxv.git_dirty": "false", "cxv.config_hash": "cfg9"},
        )
    files = {EVAL_G: {"sha256": listed_sha}}
    tracker.log_dict(
        run_id, {"build": {"grounded": {"variants": {"files": files}}}}, "manifest.json"
    )
    tracker.finish_run(run_id)
    return run_id


def _local_unscored(built: BuildResult, tmp_path: Path) -> tuple[Path, str]:
    """A grounded build dir as it was before the index existed (no freeze context)."""
    gm = write_variants(make_result(), built.out_dir, 1, pilot=False, scored=False)
    return built.out_dir / EVAL_G, str(gm["files"][EVAL_G]["sha256"])


def test_register_migrates_a_provisional_eval(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    eval_file, sha = _local_unscored(built, tmp_path)
    run_id = _finished_build_run(tracker, built, listed_sha=sha)
    path, key, own, warnings = freeze_ops.register_eval(index, tracker, eval_file, run_id)
    e = key.current
    assert e.provisional and not e.scored and e.registered_by == "migration"
    assert e.mlflow_run_id == run_id and e.git_sha == "b" * 40 and e.git_dirty is False
    end = tracker.client.get_run(run_id).info.end_time
    assert e.frozen_at == freeze_ops._iso(end)  # the run's end time, not now
    assert e.sha256 == sha and index.read_blob(sha) == eval_file.read_bytes()
    assert warnings == [] and path == index.key_path(key.template_id, 1)
    own_run = tracker.client.get_run(own)
    assert own_run.data.tags["cxv.kind"] == "eval_freeze"
    assert own_run.data.tags["cxv.build_run"] == run_id
    assert [a.path for a in tracker.client.list_artifacts(own, "eval_freeze")] == [
        "eval_freeze/eval-grounded-v1.json"
    ]
    with pytest.raises(fz.FreezeRefused, match="already has an entry"):
        freeze_ops.register_eval(index, tracker, eval_file, run_id)
    assert fz.lookup(index, "eval-grounded-v1.jsonl", sha).status == "provisional"


@pytest.mark.parametrize(
    "case", ["bad_sha", "scored", "run_missing", "run_sha", "run_no_artifact", "no_tags", "name"]
)
def test_register_refusals(
    case: str, tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    eval_file, sha = _local_unscored(built, tmp_path)
    gm_path = built.out_dir / "grounded/manifest.json"
    run_id = _finished_build_run(tracker, built, listed_sha=sha)
    if case == "bad_sha":
        eval_file.write_bytes(eval_file.read_bytes() + b"\n")
    elif case == "scored":
        data = json.loads(gm_path.read_text())
        data["scored"] = True
        gm_path.write_text(json.dumps(data))
    elif case == "run_missing":
        run_id = "0" * 32
    elif case == "run_sha":
        run_id = _finished_build_run(tracker, built, listed_sha="1" * 64)
    elif case == "run_no_artifact":
        run_id = tracker.create_child_run("no-manifest")
        tracker.set_tags(run_id, {"cxv.git_sha": "b" * 40, "cxv.git_dirty": "false"})
        tracker.finish_run(run_id)
    elif case == "no_tags":
        run_id = _finished_build_run(tracker, built, listed_sha=sha, tags=False)
    elif case == "name":
        renamed = eval_file.with_name("eval.jsonl")
        renamed.write_bytes(eval_file.read_bytes())
        eval_file = renamed
    with pytest.raises(fz.FreezeRefused):
        freeze_ops.register_eval(index, tracker, eval_file, run_id)
    assert index.all_keys() == []


def test_register_refuses_an_e_bound_to_another_template(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    eval_file, sha = _local_unscored(built, tmp_path)
    run_id = _finished_build_run(tracker, built, listed_sha=sha)
    data = json.loads((built.out_dir / "grounded/manifest.json").read_text())
    data["template"]["id"] = "other-template"
    (built.out_dir / "grounded/manifest.json").write_text(json.dumps(data))
    path = index.key_path("provisional-last-user-v1", 1)
    path.parent.mkdir(parents=True)
    other = fz.new_key_file("provisional-last-user-v1", 1, [_entry()])
    path.write_text(other.text())
    with pytest.raises(fz.FreezeConflict, match="bump the eval version"):
        freeze_ops.register_eval(index, tracker, eval_file, run_id)


def _entry() -> fz.FreezeEntry:
    return fz.FreezeEntry(
        sha256="1" * 64, content_digest="2" * 64, rows=1, template_sha256="t" * 64, scored=False,
        provisional=True, build_dir="/x", config_hash="c", mlflow_run_id="r", git_sha="g",
        git_dirty=False, frozen_at="2026-12-11T00:00:00Z", registered_by="build",
    )  # fmt: skip


def test_register_never_touches_the_hub(
    tmp_path: Path, tracker: Tracker, built: BuildResult, index: fz.FreezeIndex
) -> None:
    eval_file, sha = _local_unscored(built, tmp_path)
    run_id = _finished_build_run(tracker, built, listed_sha=sha)
    freeze_ops.register_eval(index, tracker, eval_file, run_id)  # no hub argument exists
    assert hashlib.sha256(index.read_blob(sha)).hexdigest() == sha


# --- list ------------------------------------------------------------------------------------


def test_list_shows_keys_and_blob_state(tmp_path: Path, built: BuildResult) -> None:
    code, out = freeze_ops.run_list(tmp_path / "runs")
    assert code == 0 and out["keys"] == []
    make_grounded(built, tmp_path, scored=False)
    code, out = freeze_ops.run_list(tmp_path / "runs")
    (k,) = out["keys"]
    assert code == 0 and k["tag"] == "eval-grounded-v1" and list(k["blobs"].values()) == ["ok"]
    assert k["index"].startswith("grounded-eval/")
    next((tmp_path / "runs" / "freeze" / "grounded-eval").rglob("*.json")).write_text("{")
    code, out = freeze_ops.run_list(tmp_path / "runs")
    assert code == 3 and out["status"] == "refused"
