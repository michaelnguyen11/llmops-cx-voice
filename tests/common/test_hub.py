from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cx_voice.common.hub import (
    HubClient,
    check_tag,
    dataset_repo_id,
    hf_reference,
    model_repo_id,
)


def make() -> tuple[HubClient, MagicMock]:
    api = MagicMock()
    return HubClient(api, "acme"), api


def test_repo_ids() -> None:
    assert dataset_repo_id("acme") == "acme/cx-voice-data"
    assert model_repo_id("acme", "gemma4-e4b") == "acme/cx-voice-gemma4-e4b"
    c, _ = make()
    assert c.model_repo("qwen") == "acme/cx-voice-qwen"


def test_construction_never_creates_resources() -> None:
    c, api = make()
    c.dataset_repo()
    api.create_repo.assert_not_called()


def test_ensure_repo_private_by_default() -> None:
    c, api = make()
    c.ensure_repo("acme/cx-voice-data", "dataset")
    api.create_repo.assert_called_once_with(
        repo_id="acme/cx-voice-data", repo_type="dataset", private=True, exist_ok=True
    )


def test_push_folder_returns_sha(tmp_path: Path) -> None:
    c, api = make()
    api.upload_folder.return_value = SimpleNamespace(oid="abc123")
    sha = c.push_folder("acme/cx-voice-data", "dataset", tmp_path, "data v1")
    assert sha == "abc123"
    kwargs = api.upload_folder.call_args.kwargs
    assert kwargs["commit_message"] == "data v1"
    assert kwargs["folder_path"] == str(tmp_path)
    assert kwargs["path_in_repo"] is None


@pytest.mark.parametrize("tag", ["v1", "v12", "eval-v1"])
def test_valid_tags(tag: str) -> None:
    assert check_tag(tag) == tag


@pytest.mark.parametrize("tag", ["1", "v", "main", "eval-1", "v1.0", "V1"])
def test_invalid_tags(tag: str) -> None:
    with pytest.raises(ValueError):
        check_tag(tag)


def test_create_tag_validates_and_calls_api() -> None:
    c, api = make()
    c.create_tag("acme/cx-voice-data", "dataset", "v3", revision="abc")
    api.create_tag.assert_called_once_with(
        "acme/cx-voice-data", tag="v3", revision="abc", repo_type="dataset"
    )
    with pytest.raises(ValueError):
        c.create_tag("acme/cx-voice-data", "dataset", "latest")


def test_resolve_and_list_tags() -> None:
    c, api = make()
    api.repo_info.return_value = SimpleNamespace(sha="deadbeef")
    assert c.resolve_tag("r", "model", "v2") == "deadbeef"
    api.repo_info.assert_called_once_with("r", revision="v2", repo_type="model")
    api.list_repo_refs.return_value = SimpleNamespace(
        tags=[
            SimpleNamespace(name="v1", target_commit="a"),
            SimpleNamespace(name="v2", target_commit="b"),
        ]
    )
    assert c.list_tags("r", "model") == {"v1": "a", "v2": "b"}


def test_resolve_without_sha_raises() -> None:
    c, api = make()
    api.repo_info.return_value = SimpleNamespace(sha=None)
    with pytest.raises(LookupError):
        c.resolve_tag("r", "model", "v2")


def test_hf_reference() -> None:
    assert hf_reference("a/d", "dataset", "abc") == "hf://datasets/a/d@abc"
    assert hf_reference("a/m", "model", "abc") == "hf://a/m@abc"
