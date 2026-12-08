from typer.testing import CliRunner

from cx_voice.cli import app


def test_help_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("data", "train", "eval", "gate", "publish", "serve", "feedback", "queue"):
        assert cmd in result.output
