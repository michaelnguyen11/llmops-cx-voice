"""Markdown / slop checks and reply stats (roadmap step 1; spec 5 L1 rows)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from cx_voice.eval import reply_checks as rc


@pytest.mark.parametrize(
    "text",
    [
        "Steps:\n- open settings\n- click reset",
        "1. Open settings\n2. Click reset",
        "  * indented bullet",
        "• bullet dot",
        "## Reset",
        "Please **restart** the app",
        "Please __restart__ the app",
    ],
)
def test_markdown_found(text: str) -> None:
    assert rc.has_markdown(text)


@pytest.mark.parametrize(
    "text",
    [
        "Sure, try restarting the app.",
        "Price is 5 - 10 dollars",
        "Call me at #4 desk",
        "#hashtag without space",
        "2*3*4 = 24",
        "snake_case_name here",
        "**",
        "1.5 GB is the limit",
    ],
)
def test_markdown_not_found(text: str) -> None:
    assert not rc.has_markdown(text)


def test_slop_patterns_from_repo_file() -> None:
    pats = rc.load_slop_patterns()
    assert pats
    assert rc.slop_matches("Great question! I'd be happy to help.", pats) == 2
    assert rc.slop_matches("GREAT QUESTION", pats) == 1
    assert rc.slop_matches("Restart the router.", pats) == 0


def test_slop_file_skips_comments_and_blank(tmp_path: Path) -> None:
    f = tmp_path / "s.txt"
    f.write_text("# comment\n\nfoo bar\n  baz  \n")
    pats = rc.load_slop_patterns(f)
    assert [p.pattern for p in pats] == ["foo bar", "baz"]
    f.write_text("# only comments\n")
    with pytest.raises(ValueError, match="no slop patterns"):
        rc.load_slop_patterns(f)


def test_percentile_matches_numpy_linear() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 10.0]
    assert rc.percentile(xs, 50) == 3.0
    assert rc.percentile(xs, 90) == pytest.approx(7.6)
    assert rc.percentile([5.0], 90) == 5.0
    with pytest.raises(ValueError):
        rc.percentile([], 50)
    with pytest.raises(ValueError):
        rc.percentile(xs, 101)


def test_reply_stats() -> None:
    pats = rc.load_slop_patterns()
    replies = [
        ("Restart it.", 4),
        ("- step one\n- step two", 10),
        ("Great question! Rest assured.", 8),
        ("x", 256),
    ]
    s = rc.reply_stats(replies, pats, max_len=256)
    assert s is not None
    assert s.n == 4
    assert s.len_mean == pytest.approx((4 + 10 + 8 + 256) / 4)
    assert s.truncated_share == 0.25
    assert s.markdown_share == 0.25
    assert s.slop_share == 0.25
    assert s.slop_per_100 == 50.0
    m = s.as_metrics("completion_")
    assert m["completion_len_p90"] == pytest.approx(rc.percentile([4, 10, 8, 256], 90))
    assert set(m) == {
        "completion_n",
        "completion_len_mean",
        "completion_len_p50",
        "completion_len_p90",
        "completion_truncated_share",
        "completion_markdown_share",
        "completion_slop_share",
        "completion_slop_per_100",
    }
    assert rc.reply_stats([], pats) is None
    assert rc.reply_stats([("a", 9)], pats).truncated_share == 0.0  # type: ignore[union-attr]


@pytest.mark.parametrize("module", ["reply_checks", "probe"])
def test_stdlib_only(module: str) -> None:
    """The swift image imports these through the plugin: standard library only."""
    path = Path(rc.__file__).with_name(f"{module}.py")
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    assert roots - {"__future__"} <= set(sys.stdlib_module_names)


@pytest.mark.parametrize(
    ("text", "stuck"),
    [
        (
            "Could you confirm:\n\n" + "1. Is this a local or a remote repository?\n" * 9 + "1. Is",
            True,
        ),
        ("See git log" + " and a restart and a flush" * 20, True),
        ("Could you attach the full mongod log?", False),
        ("\n".join(f"{i}. Step {i}: open page {i * 7} and save it" for i in range(1, 12)), False),
        ("", False),
    ],
)
def test_is_stuck(text: str, stuck: bool) -> None:
    assert rc.is_stuck(text) is stuck
