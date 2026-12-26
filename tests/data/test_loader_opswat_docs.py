"""opswat_docs loader (ADR-023): offline, the file fetch is monkeypatched."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import SourceConfig, load_data_config
from cx_voice.common.rag_prompt import TEMPLATE_ID
from cx_voice.data.format import FormatReport, sft_rows, voice_eval_items
from cx_voice.data.loaders import LoaderError, load_source, opswat_docs
from cx_voice.data.publish import DATA_DIRS
from cx_voice.data.redact import TECHNICAL_SOURCES
from cx_voice.data.splits import split_key

REV = "a" * 40
PAGE = "https://www.opswat.com/docs/mdemail/knowledge-base/mail-loop"


def row(n: int = 1, **kw: Any) -> dict[str, Any]:
    return {
        "id": f"q01.{n}",
        "url": PAGE,
        "product": "MetaDefender Email Gateway Security",
        "title": "Mail loop",
        "kind": "answer",
        "customer": "Outgoing mail loops.",
        "reply": "Use a dedicated relay server.",
        "documents": [
            {"title": "Reorder rules", "text": "Drag the rule."},
            {"title": "Mail loop", "text": "The relay is the same server as the MTA."},
        ],
        "read_on": "2026-12-26",
        "written_by": "claude-opus-5-5",
        "human_reviewed": False,
        **kw,
    }


def cfg(**kw: Any) -> SourceConfig:
    kw = {"hf_id": "org/cx-voice-data", "revision": REV, "license": "LicenseRef-x", **kw}
    return SourceConfig(role="voice", **kw)


@pytest.fixture
def file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "opswat-docs.jsonl"
    path.write_text("".join(json.dumps(row(n)) + "\n" for n in (1, 2)))

    def download(repo: str, name: str, *, repo_type: str, revision: str) -> str:
        assert (repo, name) == ("org/cx-voice-data", opswat_docs.FILE)
        assert (repo_type, revision) == ("dataset", REV)
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    return path


def test_documents_are_in_the_customer_turn(file: Path) -> None:
    convs = list(load_source("opswat_docs", cfg()))
    assert [c.conversation_id for c in convs] == ["opswat_docs:q01.1", "opswat_docs:q01.2"]
    customer, agent = convs[0].turns
    assert (customer.role, agent.role) == ("customer", "agent")
    assert customer.text.index("Drag the rule.") < customer.text.index("The relay is the same")
    assert customer.text.endswith("\n\nOutgoing mail loops.")
    assert agent.text == "Use a dedicated relay server."
    # nothing the reply could link to, and the page address is never shown
    assert 'link="yes"' not in customer.text.split("</documents>")[0]
    assert "opswat.com" not in customer.text


def test_rows_say_who_wrote_them_and_where_from(file: Path) -> None:
    meta = next(iter(load_source("opswat_docs", cfg()))).meta or {}
    assert meta["written_by"] == "claude-opus-5-5" and meta["human_reviewed"] is False
    assert meta["url"] == PAGE and meta["template_id"] == TEMPLATE_ID
    assert meta["hf_revision"] == REV


def test_examples_of_a_page_share_a_split(file: Path) -> None:
    a, b = load_source("opswat_docs", cfg())
    assert split_key(a) == split_key(b)


def test_needs_a_pinned_revision(file: Path) -> None:
    with pytest.raises(LoaderError, match="pinned revision"):
        list(load_source("opswat_docs", cfg(revision=None)))


def test_a_row_without_documents_is_refused(file: Path) -> None:
    file.write_text(json.dumps(row(documents=[])) + "\n")
    with pytest.raises(LoaderError, match=r"q01\.1 has no documents"):
        list(load_source("opswat_docs", cfg()))


@pytest.mark.parametrize("reply", ["See {{link:1}}.", "See https://www.opswat.com/docs."])
def test_a_reply_with_a_link_is_refused(file: Path, reply: str) -> None:
    file.write_text(json.dumps(row(reply=reply)) + "\n")
    with pytest.raises(LoaderError, match="holds an OPSWAT link"):
        list(load_source("opswat_docs", cfg()))


def test_a_turn_the_judge_would_cut_is_refused(file: Path) -> None:
    page = [{"title": "Mail loop", "text": "x" * opswat_docs.MAX_CHARS}]
    file.write_text(json.dumps(row(documents=page)) + "\n")
    with pytest.raises(LoaderError, match="over 4000"):
        list(load_source("opswat_docs", cfg()))


def test_never_an_eval_reference(file: Path) -> None:
    """The L2 gate reads the voice references as human replies."""
    conv = next(iter(load_source("opswat_docs", cfg())))
    report = FormatReport()
    assert voice_eval_items(conv, report) == []
    assert report.skipped["eval_ai_written"] == 1
    assert len(sft_rows(conv, report)) == 1


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "is empty"),
        ("[]\n", "line 1 is not"),
        ("{\n", "line 1 is not"),
        ("{}\n", "line 1 has no"),
    ],
)
def test_a_broken_file_names_the_line(file: Path, text: str, match: str) -> None:
    file.write_text(text)
    with pytest.raises(LoaderError, match=match):
        list(load_source("opswat_docs", cfg()))


def test_an_address_the_customer_needs_is_allowed(file: Path) -> None:
    file.write_text(json.dumps(row(reply="Allow http://ocsp.example.com on the firewall.")) + "\n")
    assert len(list(load_source("opswat_docs", cfg()))) == 1


def test_a_missing_file_is_a_loader_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def download(*_: Any, **__: Any) -> str:
        raise OSError("no such file")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(LoaderError, match=r"cannot read sources/opswat-docs\.jsonl"):
        list(load_source("opswat_docs", cfg()))


def test_a_publish_never_deletes_the_file() -> None:
    assert opswat_docs.FILE.split("/")[0] not in DATA_DIRS
    assert "opswat_docs" in TECHNICAL_SOURCES


def test_the_b2b_config_pins_the_file() -> None:
    env = {"HF_ORG": "org", "CXV_JUDGE_MODEL": "m"}
    path = Path(__file__).resolve().parents[2] / "configs/data/b2b-support.yaml"
    source = load_data_config(path, env=env).sources["opswat_docs"]
    assert source.role == "voice" and source.revision is not None
