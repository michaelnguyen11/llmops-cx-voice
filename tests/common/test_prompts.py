"""Shared student system prompt and its hash (spec 2.6) [1.6]."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from cx_voice.common.prompts import (
    SOURCE_CONTEXT_PATH,
    STUDENT_SYSTEM_PATH,
    PromptMismatchError,
    brand_template,
    check_student_system,
    has_brand_prompt,
    load_prompt,
    neutral_system_sha256,
    prompt_sha256,
    render_brand,
    serving_system,
    serving_system_for,
    source_context,
    student_system,
    student_system_for,
    student_system_sha256,
)
from cx_voice.data.loaders.jira import PROJECTS

BRAND = "You are a customer support agent for {brand}, chatting with a customer on {channel}."
# The bundle hash. Last moved from 419b4785... when `opswat_docs` was added (ADR-023).
BUNDLE_SHA = "db56b3103f956bb405d906cce88d5c661eae2efa0aaed185cc767a1ddf0b5195"
# The legacy hash of the neutral text alone (models trained before 2.6).
NEUTRAL_SHA = "e8e8ea4132f25e02d64446874f79ecdf7f395b5682d2c4dc33276f421f17b1d9"


# The text format.py used as STUDENT_SYSTEM before it moved to resources/ (unchanged by the move).
FORMER_STUDENT_SYSTEM = "You are a customer support agent chatting with a customer."
REPO = Path(__file__).resolve().parents[2]


def test_resource_lives_in_repo_resources() -> None:
    assert STUDENT_SYSTEM_PATH == REPO / "resources" / "student_system.md"
    assert STUDENT_SYSTEM_PATH.is_file()


def test_text_is_unchanged_by_the_move() -> None:
    assert student_system() == FORMER_STUDENT_SYSTEM


def test_neutral_hash_is_sha256_of_the_prompt_text() -> None:
    expected = hashlib.sha256(FORMER_STUDENT_SYSTEM.encode()).hexdigest()
    assert neutral_system_sha256() == prompt_sha256(student_system()) == expected == NEUTRAL_SHA


def test_student_prompt_is_not_the_persona() -> None:
    persona = load_prompt(REPO / "resources" / "persona.md")
    assert student_system() not in persona and persona not in student_system()


def test_comment_lines_do_not_change_the_hash(tmp_path: Path) -> None:
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("<!-- one note -->\nBe brief.\n")
    b.write_text("<!-- another note -->\n\nBe brief.")
    assert student_system(a) == student_system(b) == "Be brief."
    assert student_system_sha256(a) == student_system_sha256(b)
    c = tmp_path / "c.md"
    c.write_text("Be brief!\n")
    assert student_system_sha256(c) != student_system_sha256(a)
    assert neutral_system_sha256(c) != neutral_system_sha256(a)


def _old_line_rule(path: Path) -> str:
    """The loader before review: drop lines starting with ``<!--``, then strip."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("<!--")).strip()


@pytest.mark.parametrize("name", ["student_system.md", "persona.md"])
def test_repo_prompts_load_as_before(name: str) -> None:
    path = REPO / "resources" / name
    assert load_prompt(path) == _old_line_rule(path)


def test_multiline_comment_is_fully_removed(tmp_path: Path) -> None:
    p = tmp_path / "p.md"
    p.write_text("<!-- note\n   second line of the note\n-->\nBe brief.\n<!-- tail\nnote -->\n")
    assert load_prompt(p) == "Be brief."


def test_comment_lines_leave_no_blank_line_and_inline_comments_go(tmp_path: Path) -> None:
    p = tmp_path / "p.md"
    p.write_text("Line one.\n<!-- between -->\nLine two <!-- aside --> ends.\n")
    assert load_prompt(p) == "Line one.\nLine two  ends."


def test_leading_bom_is_stripped_and_hash_unchanged(tmp_path: Path) -> None:
    plain, bom = tmp_path / "plain.md", tmp_path / "bom.md"
    plain.write_text("<!-- c -->\nBe brief.\n", encoding="utf-8")
    bom.write_bytes(b"\xef\xbb\xbf" + plain.read_bytes())
    assert load_prompt(bom) == "Be brief."
    assert student_system_sha256(bom) == student_system_sha256(plain)


@pytest.mark.parametrize("text", ["<!-- never closed\nBe brief.\n", "Be brief. -->\n"])
def test_unbalanced_comment_is_an_error(tmp_path: Path, text: str) -> None:
    p = tmp_path / "p.md"
    p.write_text(text)
    with pytest.raises(ValueError, match="unbalanced HTML comment"):
        load_prompt(p)


def test_empty_prompt_is_an_error(tmp_path: Path) -> None:
    p = tmp_path / "empty.md"
    p.write_text("<!-- only a comment -->\n\n")
    with pytest.raises(ValueError, match="no prompt text"):
        load_prompt(p)


def test_check_student_system() -> None:
    assert check_student_system(student_system_sha256()) == "brand"
    assert check_student_system(NEUTRAL_SHA) == "neutral"
    with pytest.raises(PromptMismatchError, match="neither"):
        check_student_system("0" * 64)
    with pytest.raises(PromptMismatchError):
        check_student_system(prompt_sha256("You are a helpful assistant."))


def test_serving_system_for_follows_the_model_lineage() -> None:
    assert serving_system_for(student_system_sha256()) == serving_system()
    assert serving_system_for(NEUTRAL_SHA) == student_system() == FORMER_STUDENT_SYSTEM
    with pytest.raises(PromptMismatchError):
        serving_system_for("0" * 64)


def test_serving_text_is_exact() -> None:
    assert serving_system() == (
        "You are a customer support agent for OPSWAT, chatting with a customer on web chat."
    )


def test_bundle_hash_is_pinned_and_distinct_from_the_neutral_hash() -> None:
    # Pinned: moves whenever the neutral text, the brand template or source_context.yaml changes
    # (each such change needs a new dataset vN and eval version E, spec 2.6).
    assert student_system_sha256() == BUNDLE_SHA
    assert student_system_sha256() != neutral_system_sha256()


@pytest.mark.parametrize(
    ("source", "meta", "expected"),
    [
        ("jira", {"tracker": "MongoDB"}, "MongoDB on a support ticket"),
        ("jira", {"tracker": "Jira"}, "Atlassian on a support ticket"),
        ("jira", {"tracker": "sonatype"}, "Sonatype on a support ticket"),
        ("opswat_docs", None, "OPSWAT on web chat"),  # what the served model is told
    ],
)
def test_student_system_for_brand_sources(
    source: str, meta: dict[str, str] | None, expected: str
) -> None:
    brand, channel = expected.split(" on ", 1)
    text = student_system_for(source, meta)
    assert text == render_brand(BRAND, brand, channel)
    assert has_brand_prompt(source, meta)


@pytest.mark.parametrize(
    "source,meta",
    [
        ("jira", {"tracker": "NotATracker"}),
        ("jira", {"tracker": ""}),
        ("jira", {"tracker": None}),
        ("jira", {}),
        ("jira", None),
        ("multidoc2dial", {"tracker": "MongoDB"}),
        ("xlam", None),
        ("bitext", None),
    ],
)
def test_student_system_for_falls_back_to_neutral(
    source: str, meta: dict[str, object] | None
) -> None:
    assert student_system_for(source, meta) == FORMER_STUDENT_SYSTEM
    assert not has_brand_prompt(source, meta)


def test_render_refuses_unknown_or_missing_placeholders() -> None:
    with pytest.raises(ValueError, match="placeholders"):
        render_brand("For {brand}.", "x", "y")
    with pytest.raises(ValueError, match="placeholders"):
        render_brand("For {brand} on {channel} {other}.", "x", "y")


def test_source_context_yaml_is_valid() -> None:
    ctx = source_context()
    brands = ctx["sources"]["jira"]["brands"]
    assert set(ctx["sources"]) == {"jira", "opswat_docs"}
    assert ctx["sources"]["opswat_docs"] == ctx["serving"]
    assert set(brands) == set(PROJECTS)  # every tracker we load
    # the display names the student is told: changing one needs a new dataset vN and eval version
    assert brands == {
        "MongoDB": "MongoDB",
        "Jira": "Atlassian",
        "JFrog": "JFrog",
        "Sonatype": "Sonatype",
    }
    assert all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in brands.items())
    assert len({k.casefold() for k in brands}) == len(brands)  # case-insensitive lookup is safe
    assert SOURCE_CONTEXT_PATH.parent == REPO / "resources"


def _bundle_copy(tmp_path: Path) -> tuple[Path, Path, Path]:
    neutral, tmpl, ctx = tmp_path / "n.md", tmp_path / "b.md", tmp_path / "c.yaml"
    neutral.write_text(FORMER_STUDENT_SYSTEM)
    tmpl.write_text(BRAND)
    ctx.write_text(SOURCE_CONTEXT_PATH.read_text())
    return neutral, tmpl, ctx


def _fresh_hash(neutral: Path, tmpl: Path, ctx: Path) -> str:
    """Hash after dropping the loaders' per-path caches (the tests rewrite the same paths)."""
    for loader in (student_system, brand_template, source_context):
        loader.cache_clear()
    return student_system_sha256(neutral, tmpl, ctx)


def test_bundle_hash_moves_with_each_resource(tmp_path: Path) -> None:
    neutral, tmpl, ctx = _bundle_copy(tmp_path)
    base = _fresh_hash(neutral, tmpl, ctx)
    assert base == student_system_sha256()  # the copies are the repo files
    neutral.write_text(FORMER_STUDENT_SYSTEM + "!")
    assert _fresh_hash(neutral, tmpl, ctx) != base
    neutral.write_text(FORMER_STUDENT_SYSTEM)
    tmpl.write_text(BRAND.replace("chatting", "talking"))
    assert _fresh_hash(neutral, tmpl, ctx) != base
    tmpl.write_text(BRAND)
    ctx.write_text(ctx.read_text().replace("web chat}", "live chat}", 1))
    assert _fresh_hash(neutral, tmpl, ctx) != base


def test_bundle_hash_ignores_yaml_comments_and_order(tmp_path: Path) -> None:
    neutral, tmpl, ctx = _bundle_copy(tmp_path)
    base = _fresh_hash(neutral, tmpl, ctx)
    ctx.write_text("# another note\n" + ctx.read_text())
    assert _fresh_hash(neutral, tmpl, ctx) == base


def test_template_with_bad_placeholders_is_refused(tmp_path: Path) -> None:
    neutral, tmpl, ctx = _bundle_copy(tmp_path)
    tmpl.write_text("For {brand} only.")
    with pytest.raises(ValueError, match="placeholders"):
        _fresh_hash(neutral, tmpl, ctx)


def test_invalid_source_context_is_refused(tmp_path: Path) -> None:
    ctx = tmp_path / "c.yaml"
    ctx.write_text("serving: {brand: X, channel: y}\nsources:\n  jira: {brand: Z}\n")
    source_context.cache_clear()
    with pytest.raises(ValueError, match="channel"):
        source_context(ctx)


def test_loader_imports_no_gpu_or_judge_stack() -> None:
    code = (
        "import sys, cx_voice.common.prompts\n"
        "bad = {'swift', 'vllm', 'trl', 'unsloth', 'anthropic', 'torch'} & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_comment_match_stops_at_first_close(tmp_path: Path) -> None:
    """An inline comment before text must not join a later comment line and swallow the text."""
    f = tmp_path / "p.md"
    f.write_text("<!-- a --> keep me\n<!-- b -->\nHello\n", encoding="utf-8")
    assert load_prompt(f) == "keep me\nHello"


@pytest.mark.parametrize(
    "body,match",
    [
        (
            "serving: {brand: X, channel: y}\nsources:\n  a: {brand: Z, channel: c, extra: 1}\n",
            "keys",
        ),
        (
            "serving: {brand: X, channel: y}\nsources:\n"
            "  a: {brand: Z, channel: c, brand_from: k, brands: {h: N}}\n",
            "mutually exclusive",
        ),
        ("serving: {brand: X, channel: y}\nsources:\n  a: {brand: '', channel: c}\n", "brand"),
        ("serving: {brand: X, channel: y}\nsources:\n  a: {brand: ' ', channel: c}\n", "brand"),
        (
            "serving: {brand: X, channel: y}\nsources:\n"
            "  a: {channel: c, brand_from: k, brands: {h: ''}}\n",
            "non-empty",
        ),
        (
            "serving: {brand: X, channel: y}\nsources:\n"
            "  a: {channel: c, brand_from: k, brands: {'': N}}\n",
            "non-empty",
        ),
        ("serving: {brand: X, channel: y, more: 1}\nsources: {}\n", "serving keys"),
    ],
)
def test_context_validation_rejects(tmp_path: Path, body: str, match: str) -> None:
    ctx = tmp_path / "c.yaml"
    ctx.write_text(body)
    source_context.cache_clear()
    with pytest.raises(ValueError, match=match):
        source_context(ctx)
