"""Static checks on deploy/serve/compose.yaml and ctl.sh (R.3, ADR-011). No Docker needed."""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from cx_voice.common.config import load_serve_config

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy" / "serve" / "compose.yaml"
CTL = ROOT / "deploy" / "serve" / "ctl.sh"
VAR_REF = re.compile(r"^\$\{[A-Z][A-Z0-9_]*(:?[-?+].*)?\}$")
SECRET_WORDS = ("PASSWORD", "SECRET", "TOKEN", "KEY")


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


@pytest.fixture(scope="module")
def svc(compose: dict[str, Any]) -> dict[str, Any]:
    assert list(compose["services"]) == ["serve"]
    service: dict[str, Any] = compose["services"]["serve"]
    return service


def option(svc: dict[str, Any], name: str) -> str:
    cmd = [str(c) for c in svc["command"]]
    return cmd[cmd.index(name) + 1]


def test_project_name_and_image(compose: dict[str, Any], svc: dict[str, Any]) -> None:
    assert compose["name"] == "cx-voice-serve"
    assert (
        svc["image"]
        == "cx-voice-swift:latest"
        == load_serve_config(ROOT / "configs" / "serve" / "serve.yaml").image
    )
    assert svc["pull_policy"] == "never"


def test_swift_deploy_command(svc: dict[str, Any]) -> None:
    cmd = [str(c) for c in svc["command"]]
    assert cmd[:2] == ["swift", "deploy"]
    assert option(svc, "--use_hf") == "true"
    assert option(svc, "--infer_backend") == "vllm"
    assert option(svc, "--served_model_name") == "cx-voice-uat"
    assert option(svc, "--port") == "8000"
    assert "CXV_SERVE_MODEL" in option(svc, "--model")
    assert "CXV_SERVE_REVISION" in option(svc, "--model_revision")


def test_model_is_the_merged_subfolder_at_a_commit() -> None:
    # `cxv serve set-stage` writes CXV_SERVE_MODEL=<repo>:merged and the vK commit sha as the
    # revision (swift/utils/hub_utils.py:86-104 serves the ':merged' sub-folder).
    from cx_voice.ops.serve_stage import Target, serve_env_text

    text = serve_env_text(Target("7", "v2", "acme/cx-voice-qwen35-4b", "c" * 40, {}))
    values = dict(line.split("=", 1) for line in text.splitlines())
    assert values["CXV_SERVE_MODEL"] == "acme/cx-voice-qwen35-4b:merged"
    assert values["CXV_SERVE_REVISION"] == "c" * 40 and values["CXV_SERVE_TAG"] == "v2"
    assert not any(w in text.upper() for w in SECRET_WORDS)
    assert ":merged" in COMPOSE.read_text() and "hub_utils.py:86-104" in COMPOSE.read_text()


def test_thinking_is_off(svc: dict[str, Any]) -> None:
    assert option(svc, "--enable_thinking") == "false"
    assert "--enable_thinking=true" not in [str(c) for c in svc["command"]]


def test_vllm_defaults_match_serve_yaml(svc: dict[str, Any]) -> None:
    cfg = load_serve_config(ROOT / "configs" / "serve" / "serve.yaml")
    length = option(svc, "--vllm_max_model_len")
    assert length == f"${{CXV_SERVE_MAX_MODEL_LEN:-{cfg.max_model_len}}}"
    util = option(svc, "--vllm_gpu_memory_utilization")
    assert util == f"${{CXV_SERVE_GPU_MEM_UTIL:-{cfg.gpu_memory_utilization}}}"
    assert svc["ports"] == [f"127.0.0.1:${{CXV_SERVE_PORT:-{cfg.port}}}:8000"]


def test_port_is_loopback_only(svc: dict[str, Any]) -> None:
    assert svc["ports"]
    for port in svc["ports"]:
        assert isinstance(port, str) and port.startswith("127.0.0.1:"), port


def test_restart_policy(svc: dict[str, Any]) -> None:
    assert svc["restart"] == "unless-stopped"


def test_memory_limit_and_swap_equal(svc: dict[str, Any]) -> None:
    assert svc["mem_limit"] == svc["memswap_limit"]
    assert "CXV_SERVE_MEM_LIMIT_GB" in svc["mem_limit"] and svc["mem_limit"].endswith("g")


def test_gpu_reserved(svc: dict[str, Any]) -> None:
    devices = svc["deploy"]["resources"]["reservations"]["devices"]
    assert devices == [{"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]


def test_hf_cache_volume(svc: dict[str, Any]) -> None:
    assert any(str(v).endswith(":/hf-cache") for v in svc["volumes"])
    assert svc["environment"]["HF_HOME"] == "/hf-cache"


def test_secrets_are_variable_references_only(svc: dict[str, Any]) -> None:
    env = svc["environment"]
    secrets = [k for k in env if any(w in k.upper() for w in SECRET_WORDS)]
    assert secrets == ["HF_TOKEN"]
    for key in secrets:
        assert VAR_REF.match(str(env[key])), key
    assert not re.search(r"hf_[A-Za-z0-9]{10,}", COMPOSE.read_text())


def _run_ctl(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CTL), *args], capture_output=True, text=True, env={"PATH": os.environ["PATH"], **env}
    )


def test_ctl_refuses_without_env_file(tmp_path: Path) -> None:
    r = _run_ctl(["status"], {"CXV_ENV_FILE": str(tmp_path / "missing.env")})
    assert r.returncode == 1 and "not found" in r.stderr


def test_ctl_refuses_group_readable_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=x\n")
    env_file.chmod(0o640)
    r = _run_ctl(["status"], {"CXV_ENV_FILE": str(env_file)})
    assert r.returncode == 1 and "chmod 600" in r.stderr


@pytest.fixture
def fake_docker(tmp_path: Path) -> Path:
    path = tmp_path / "docker"
    path.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> {tmp_path}/calls\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def ctl_env(tmp_path: Path, fake_docker: Path, extra: str = "") -> dict[str, str]:
    env_file = tmp_path / ".env"
    env_file.write_text(f"HF_TOKEN=secret_value\nCXV_CACHE_DIR={tmp_path}/cache\n{extra}")
    env_file.chmod(0o600)
    return {
        "CXV_ENV_FILE": str(env_file),
        "CXV_DOCKER_CMD": str(fake_docker),
        "HOME": str(tmp_path),
    }


def test_ctl_down_uses_compose_project_and_no_secret_on_cmdline(
    tmp_path: Path, fake_docker: Path
) -> None:
    r = _run_ctl(["down"], ctl_env(tmp_path, fake_docker))
    assert r.returncode == 0, r.stderr
    call = (tmp_path / "calls").read_text()
    assert "compose" in call and "-p cx-voice-serve" in call and call.rstrip().endswith("down")
    assert "deploy/serve/compose.yaml" in call and "secret_value" not in call


def test_ctl_with_sg_prefix_runs_docker_compose(tmp_path: Path, fake_docker: Path) -> None:
    """`sg docker -c STRING` runs STRING with sh: it must start with `docker compose`."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    sg = bindir / "sg"
    sg.write_text('#!/bin/sh\nexec sh -c "$3"\n')
    docker = bindir / "docker"
    docker.write_text(fake_docker.read_text())
    for p in (sg, docker):
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    env = ctl_env(tmp_path, fake_docker)
    env.update({"CXV_DOCKER_CMD": "sg docker -c", "PATH": f"{bindir}:{os.environ['PATH']}"})
    r = _run_ctl(["down"], env)
    assert r.returncode == 0, r.stderr
    (line,) = (tmp_path / "calls").read_text().splitlines()
    assert line.startswith("compose --env-file ") and "-p cx-voice-serve" in line
    assert line.endswith("down")  # fake docker records its own argv: it was run as `docker`


def test_ctl_rejects_unknown_mode(tmp_path: Path, fake_docker: Path) -> None:
    assert _run_ctl(["bogus"], ctl_env(tmp_path, fake_docker)).returncode == 2


def test_verbose_off_so_replies_are_not_logged(svc: dict[str, Any]) -> None:
    # swift/arguments/deploy_args.py:45 defaults verbose=True; deploy.py:259-260 logs request_info
    assert option(svc, "--verbose") == "false"


def test_compile_caches_are_persistent_and_home_is_tmpfs(svc: dict[str, Any]) -> None:
    env = svc["environment"]
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME"):
        assert str(env[key]).startswith("/compile-cache/"), key
    assert any(str(v).endswith(":/compile-cache") for v in svc["volumes"])
    assert env["HOME"].startswith("/tmp") and "/tmp" in svc["tmpfs"]


@pytest.fixture
def env_docker(tmp_path: Path) -> Path:
    path = tmp_path / "docker"
    show = "model=${CXV_SERVE_MODEL-UNSET} rev=${CXV_SERVE_REVISION-UNSET}"
    path.write_text(f'#!/usr/bin/env bash\necho "{show}" >> {tmp_path}/seen\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def seen(tmp_path: Path) -> str:
    return (tmp_path / "seen").read_text().strip()


def test_ctl_up_serve_env_overrides_empty_values_from_env(tmp_path: Path, env_docker: Path) -> None:
    env = ctl_env(tmp_path, env_docker)
    env.update({"CXV_SERVE_MODEL": "", "CXV_SERVE_REVISION": "wrong"})  # the worker unit's env
    serve_env = tmp_path / "cache" / "serve" / "serve.env"
    serve_env.parent.mkdir(parents=True)
    serve_env.write_text("CXV_SERVE_MODEL=acme/repo:merged\nCXV_SERVE_REVISION=" + "c" * 40 + "\n")
    r = _run_ctl(["up"], env)
    assert r.returncode == 0, r.stderr
    assert seen(tmp_path) == f"model=acme/repo:merged rev={'c' * 40}"


def test_ctl_up_without_serve_env_unsets_empty_values(tmp_path: Path, env_docker: Path) -> None:
    env = ctl_env(tmp_path, env_docker)
    env.update({"CXV_SERVE_MODEL": "", "CXV_SERVE_REVISION": ""})
    assert _run_ctl(["up"], env).returncode == 0
    assert seen(tmp_path) == "model=UNSET rev=UNSET"  # compose then reports the missing value


def test_ctl_creates_compile_cache_mode_700(tmp_path: Path, env_docker: Path) -> None:
    assert _run_ctl(["down"], ctl_env(tmp_path, env_docker)).returncode == 0
    cache = tmp_path / "cache" / "serve" / "compile-cache"
    assert cache.is_dir() and stat.S_IMODE(cache.stat().st_mode) == 0o700
