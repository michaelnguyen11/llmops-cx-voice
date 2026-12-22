"""Checks on deploy/systemd: the cxv-queue user unit and its installer (R.13, ADR-011).

The installer runs against a fake checkout with stub ``systemctl``/``loginctl`` on PATH, so no
unit is installed on the host. ``systemd-analyze verify`` runs when it is available.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UNIT = ROOT / "deploy" / "systemd" / "cxv-queue.service"
INSTALL = ROOT / "deploy" / "systemd" / "install.sh"


def _unit_keys(text: str) -> dict[str, list[str]]:
    keys: dict[str, list[str]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "[")):
            continue
        key, _, value = line.partition("=")
        keys.setdefault(key, []).append(value)
    return keys


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    """A main repo with a .env, a stable worker checkout (git worktree) and stub systemd tools."""
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "init"],
        check=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        },
    )
    env_file = repo / ".env"
    env_file.write_text('CXV_MEM_FLOOR_GB=18\nCXV_DOCKER_CMD="sg docker -c"\n')
    env_file.chmod(0o600)
    checkout = tmp_path / "worker"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(checkout)], check=True
    )
    cxv = checkout / ".venv" / "bin" / "cxv"
    cxv.parent.mkdir(parents=True)
    cxv.write_text("#!/bin/sh\nexit 0\n")
    cxv.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    for tool in ("systemctl", "loginctl"):
        stub = bin_dir / tool
        stub.write_text(f'#!/bin/sh\necho "{tool} $*" >> "{log}"\n')
        stub.chmod(0o755)
    return {
        "repo": repo,
        "env_file": env_file,
        "checkout": checkout,
        "bin": bin_dir,
        "log": log,
        "xdg": tmp_path / "xdg",
    }


def _install(w: dict[str, Path], *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PATH": f"{w['bin']}{os.pathsep}{os.environ['PATH']}",
        "XDG_CONFIG_HOME": str(w["xdg"]),
    }
    return subprocess.run(
        ["bash", str(INSTALL), *args], capture_output=True, text=True, env=env, check=False
    )


def _rendered(w: dict[str, Path]) -> Path:
    return w["xdg"] / "systemd" / "user" / "cxv-queue.service"


def test_template_keeps_the_safety_settings() -> None:
    keys = _unit_keys(UNIT.read_text())
    assert keys["ExecStart"] == ["@CHECKOUT@/.venv/bin/cxv queue worker"]
    assert keys["WorkingDirectory"] == ["@CHECKOUT@"]
    assert keys["EnvironmentFile"] == ["@ENV_FILE@"]
    assert keys["Environment"] == ["CXV_ENV_FILE=@ENV_FILE@"]
    assert keys["KillMode"] == ["mixed"]
    assert keys["Restart"] == ["on-failure"]
    assert keys["RestartPreventExitStatus"] == ["3"]
    assert keys["WantedBy"] == ["default.target"]
    assert "/etc/" not in UNIT.read_text().replace("never /etc", "")


def test_installer_is_executable() -> None:
    assert INSTALL.stat().st_mode & stat.S_IXUSR


def test_install_renders_checkout_and_repo_env(world: dict[str, Path]) -> None:
    res = _install(world, str(world["checkout"]))
    assert res.returncode == 0, res.stderr
    text = _rendered(world).read_text()
    assert "@" not in "".join(line for line in text.splitlines() if not line.startswith("#"))
    keys = _unit_keys(text)
    checkout = world["checkout"].resolve()
    env_file = world["env_file"].resolve()
    assert keys["ExecStart"] == [f"{checkout}/.venv/bin/cxv queue worker"]
    assert keys["EnvironmentFile"] == [str(env_file)]
    assert keys["Environment"] == [f"CXV_ENV_FILE={env_file}"]
    calls = world["log"].read_text()
    assert "systemctl --user enable --now cxv-queue" in calls
    assert "linger is off" in res.stderr  # stub loginctl prints nothing


def test_no_start_enables_without_starting(world: dict[str, Path]) -> None:
    res = _install(world, "--no-start", str(world["checkout"]))
    assert res.returncode == 0, res.stderr
    calls = world["log"].read_text().splitlines()
    assert "systemctl --user enable cxv-queue" in calls
    assert not any("--now" in c for c in calls)


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("session_worktree", "session worktree"),
        ("etc_env", "never /etc"),
        ("open_env", "chmod 600"),
        ("low_floor", "below 18"),
        ("no_venv", "make setup"),
    ],
)
def test_install_refuses(world: dict[str, Path], setup: str, message: str) -> None:
    args = [str(world["checkout"])]
    if setup == "session_worktree":
        wt = world["repo"] / ".claude" / "worktrees" / "s1"
        shutil.copytree(world["checkout"], wt, symlinks=True)
        args = [str(wt)]
    elif setup == "etc_env":
        if not Path("/etc/hostname").is_file():
            pytest.skip("no /etc/hostname to point at")
        args = ["--env-file", "/etc/hostname", *args]
    elif setup == "open_env":
        world["env_file"].chmod(0o644)
    elif setup == "low_floor":
        world["env_file"].write_text("CXV_MEM_FLOOR_GB=8\n")
    elif setup == "no_venv":
        (world["checkout"] / ".venv" / "bin" / "cxv").unlink()
    res = _install(world, *args)
    assert res.returncode != 0
    assert message in res.stderr
    assert not _rendered(world).exists()


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze not found")
def test_rendered_unit_verifies(world: dict[str, Path]) -> None:
    assert _install(world, str(world["checkout"])).returncode == 0
    res = subprocess.run(
        ["systemd-analyze", "--user", "verify", str(_rendered(world))],
        capture_output=True,
        text=True,
        check=False,
    )
    # verify also lints unrelated host units; only lines about this unit count.
    ours = [line for line in res.stderr.splitlines() if "cxv-queue" in line]
    assert not ours, ours
