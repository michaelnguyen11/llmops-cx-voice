"""MultiDoc2Dial loader on a hand-made fixture in the real file shape [G.2]."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import SourceConfig
from cx_voice.data.loaders import LOADERS, LoaderError
from cx_voice.data.loaders import multidoc2dial as md

FIX = json.loads((Path(__file__).parent / "fixtures" / "multidoc2dial.json").read_text())
D1 = "Retirement Benefits#1_0"
D2 = "Renew Your Driver License#1_0"


def cfg() -> SourceConfig:
    return SourceConfig(role="grounded", url="https://example.com/md2d", license="Apache-2.0")


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    (d / "multidoc2dial_doc.json").write_text(json.dumps(FIX["doc"]))
    (d / "multidoc2dial_dial_train.json").write_text(json.dumps(FIX["train"]))
    (d / "multidoc2dial_dial_validation.json").write_text(json.dumps(FIX["validation"]))
    monkeypatch.setattr(md, "ensure_data", lambda *a, **k: d)
    return d


def test_registered() -> None:
    assert LOADERS["multidoc2dial"] is md.load


def test_docs_become_section_chunks(data_dir: Path) -> None:
    chunks, _ = md.load_docs()
    by_id = {c.id: c for c in chunks}
    assert len(chunks) == 6  # 3 sections in each of the 2 docs
    c = by_id[f"{D1}#1"]
    assert (c.doc_id, c.chunk_index, c.title, c.url) == (D1, 1, "How to apply", None)
    assert c.content == "You can apply for retirement benefits online. It takes about 15 minutes."
    assert (c.source_system, c.knowledge_domain) == ("multidoc2dial", "ssa")
    assert by_id[f"{D2}#1"].title == "Renew Your Driver License#1"  # empty heading: doc title
    assert by_id[f"{D1}#t_0"].chunk_index == 0


def test_dialogue_and_gold_sections(data_dir: Path) -> None:
    convs = {c.conversation_id: c for c in md.load(cfg())}
    assert sorted(convs) == ["multidoc2dial:d1", "multidoc2dial:d2", "multidoc2dial:d3"]
    c = convs["multidoc2dial:d1"]
    assert (c.source, c.license, c.language, c.intent) == (
        "multidoc2dial",
        "Apache-2.0",
        "en",
        "ssa",
    )
    assert [t.role for t in c.turns] == ["customer", "agent", "customer", "agent"]
    assert c.turns[0].text == "How do I apply for retirement benefits?"  # whitespace normalised
    meta: dict[str, Any] = c.meta or {}
    assert (meta["domain"], meta["split"], meta["source_role"]) == ("ssa", "train", "grounded")
    assert set(meta["grounding"]) == {"1", "3"}  # agent turn indexes only
    g1 = meta["grounding"]["1"]
    assert g1["da"] == "respond_solution"
    assert [r["id_sp"] for r in g1["refs"]] == ["2", "3"]
    assert g1["refs"][0] == {"doc_id": D1, "id_sp": "2", "label": "solution"}
    assert g1["gold_sections"] == [f"{D1}#1"]  # spans 2 and 3 share one section
    assert meta["grounding"]["3"]["gold_sections"] == [f"{D1}#2"]
    assert convs["multidoc2dial:d3"].meta["split"] == "validation"  # type: ignore[index]


def test_zip_extraction_is_safe_and_selective(tmp_path: Path) -> None:
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for m in md.MEMBERS:
            zf.writestr(m, "{}")
        zf.writestr("__MACOSX/multidoc2dial/._x", "junk")
        zf.writestr("multidoc2dial/multidoc2dial_dial_test.json", "{}")
        zf.writestr("../evil.txt", "x")
    dest = tmp_path / "out"
    dest.mkdir()
    md.extract_members(z, dest)
    assert sorted(p.name for p in dest.iterdir()) == sorted(Path(m).name for m in md.MEMBERS)
    assert not (tmp_path / "evil.txt").exists()


def test_missing_member_is_an_error(tmp_path: Path) -> None:
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(md.DOC_MEMBER, "{}")
    with pytest.raises(LoaderError, match="no member"):
        md.extract_members(z, tmp_path)


def test_ensure_data_checks_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_dl(url: str, dest: Path, sha256: str) -> None:
        dest.write_bytes(b"not the zip")
        if md._sha256(dest) != sha256:
            raise LoaderError("sha256 mismatch")

    monkeypatch.setattr(md, "_download_zip", fake_dl)
    with pytest.raises(LoaderError, match="sha256"):
        md.ensure_data(dest=tmp_path / "d")
