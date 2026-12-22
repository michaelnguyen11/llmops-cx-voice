from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cx_voice.common.hub import HubClient, check_tag


def test_check_tag() -> None:
    assert check_tag("v3") == "v3"
    assert check_tag("eval-v1") == "eval-v1"
    assert check_tag("v1-approved") == "v1-approved"
    assert check_tag("eval-grounded-v2") == "eval-grounded-v2"
    for bad in ("3", "latest", "v1-approved-x", "eval-v1-approved", "v"):
        with pytest.raises(ValueError):
            check_tag(bad)


def test_check_tag_variant_suffix() -> None:
    assert check_tag("v3b") == "v3b"
    assert check_tag("v3b-approved") == "v3b-approved"
    for bad in (
        "v3B",
        "v3bb",
        "v3-b",
        "vb",
        "3b",
        "eval-v3b",
        "eval-grounded-v3b",
        "v3b-approved-x",
    ):
        with pytest.raises(ValueError):
            check_tag(bad)


def test_ensure_repo_private_exist_ok() -> None:
    api = MagicMock()
    HubClient("tok", api).ensure_repo("acme/x", "model")
    api.create_repo.assert_called_once_with(
        repo_id="acme/x", repo_type="model", private=True, exist_ok=True
    )


def test_upload_folder_path_in_repo(tmp_path: Path) -> None:
    api = MagicMock()
    api.upload_folder.return_value = SimpleNamespace(oid="c0ffee")
    sha = HubClient("tok", api).upload_folder("acme/x", "model", tmp_path, "m", "runs/r1")
    assert sha == "c0ffee"
    kw = api.upload_folder.call_args.kwargs
    assert kw["path_in_repo"] == "runs/r1" and kw["folder_path"] == str(tmp_path)


def test_tag_and_resolve() -> None:
    api = MagicMock()
    api.repo_info.return_value = SimpleNamespace(sha="abc")
    hub = HubClient("tok", api)
    hub.create_tag("acme/x", "dataset", "v2", revision="abc")
    api.create_tag.assert_called_once_with("acme/x", tag="v2", revision="abc", repo_type="dataset")
    assert hub.resolve_revision("acme/x", "dataset", "v2") == "abc"
    with pytest.raises(ValueError):
        hub.create_tag("acme/x", "dataset", "bogus")
    api.repo_info.return_value = SimpleNamespace(sha=None)
    with pytest.raises(LookupError):
        hub.resolve_revision("acme/x", "dataset", "v2")


def test_download_snapshot_pins_revision(tmp_path: Path) -> None:
    with patch("cx_voice.common.hub.snapshot_download", return_value=str(tmp_path)) as sd:
        out = HubClient("tok", MagicMock()).download_snapshot("a/b", "dataset", "sha1", tmp_path)
    assert out == tmp_path
    assert sd.call_args.kwargs["revision"] == "sha1"
    assert sd.call_args.kwargs["local_dir"] == str(tmp_path)


def test_token_not_in_repr() -> None:
    assert "supersecret" not in repr(HubClient("supersecret", MagicMock()))


def test_ensure_repo_refuses_public() -> None:
    api = MagicMock()
    with pytest.raises(ValueError):
        HubClient("tok", api).ensure_repo("acme/x", "model", private=False)
    api.create_repo.assert_not_called()


def test_repo_exists_list_tags_and_read_file(tmp_path: Path) -> None:
    api = MagicMock()
    api.repo_exists.return_value = True
    api.list_repo_refs.return_value = SimpleNamespace(
        tags=[SimpleNamespace(name="v1"), SimpleNamespace(name="eval-v1")]
    )
    f = tmp_path / "x.jsonl"
    f.write_bytes(b"abc")
    api.hf_hub_download.return_value = str(f)
    hub = HubClient("tok", api)
    assert hub.repo_exists("acme/x", "dataset")
    assert hub.list_tags("acme/x", "dataset") == ["v1", "eval-v1"]
    assert hub.read_file("acme/x", "dataset", "eval/eval-v1.jsonl", "eval-v1") == b"abc"
    assert api.hf_hub_download.call_args.kwargs["revision"] == "eval-v1"


def test_upload_folder_passes_ignore_patterns(tmp_path: Path) -> None:
    api = MagicMock()
    api.upload_folder.return_value = SimpleNamespace(oid="c0ffee")
    HubClient("tok", api).upload_folder("a/b", "dataset", tmp_path, "m", ignore_patterns=["eval/*"])
    assert api.upload_folder.call_args.kwargs["ignore_patterns"] == ["eval/*"]


def test_commit_files_is_one_create_commit_with_deletes_and_adds(tmp_path: Path) -> None:
    (tmp_path / "sft").mkdir()
    (tmp_path / "sft" / "test.jsonl").write_text("x")
    api = MagicMock()
    api.create_commit.return_value = SimpleNamespace(oid="c0ffee")
    sha = HubClient("tok", api).commit_files(
        "a/b", "dataset", tmp_path, ["sft/test.jsonl"], ["sft/dev.jsonl"], "m", "p" * 40
    )
    assert sha == "c0ffee" and api.create_commit.call_count == 1
    kw = api.create_commit.call_args.kwargs
    assert kw["parent_commit"] == "p" * 40 and kw["repo_type"] == "dataset"
    assert [(type(o).__name__, o.path_in_repo) for o in kw["operations"]] == [
        ("CommitOperationDelete", "sft/dev.jsonl"),
        ("CommitOperationAdd", "sft/test.jsonl"),
    ]


def test_list_files_pins_the_revision() -> None:
    api = MagicMock()
    api.list_repo_files.return_value = ["a", "sft/b"]
    assert HubClient("tok", api).list_files("a/b", "dataset", "abc") == ["a", "sft/b"]
    assert api.list_repo_files.call_args.kwargs["revision"] == "abc"


def test_is_private_and_commit_title() -> None:
    api = MagicMock()
    api.repo_info.return_value = SimpleNamespace(private=True)
    api.list_repo_commits.return_value = [SimpleNamespace(title="v1: msg")]
    hub = HubClient("tok", api)
    assert hub.is_private("acme/x", "model") is True
    api.repo_info.return_value = SimpleNamespace(private=False)
    assert hub.is_private("acme/x", "model") is False
    assert hub.commit_title("acme/x", "model", "main") == "v1: msg"
    api.list_repo_commits.return_value = []
    assert hub.commit_title("acme/x", "model", "main") == ""
