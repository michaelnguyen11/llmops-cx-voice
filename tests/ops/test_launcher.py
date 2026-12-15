"""Launcher: docker run argv, env allowlist, image id (ADR-011, NFR-6)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fakes import FAKE_IMAGE_ID, SECRET_VALUES

from cx_voice.common.env import Settings
from cx_voice.ops.launcher import (
    LaunchError,
    LaunchSpec,
    docker_argv,
    docker_prefix,
    job_env,
    launch_spec,
)

BASE = {
    "PATH": "/usr/bin",
    "HOME": "/home/u",
    "POSTGRES_PASSWORD": "pg",
    "MLFLOW_AUTH_ADMIN_PASSWORD": "a",
}
EXTRA = {"CXV_PARENT_RUN_ID": "parent123", "EVIL": "x"}


def make_spec(settings: Settings, docker_bin: Path, tmp_path: Path) -> LaunchSpec:
    base = {**BASE, "CXV_DOCKER_CMD": str(docker_bin), "HF_HOME": str(tmp_path / "hf")}
    return launch_spec(
        settings=settings,
        base=base,
        image="swift",
        job_id="job1",
        command=["swift", "sft", "configs/swift/x.yaml"],
        repo=tmp_path / "repo",
        extra=EXTRA,
    )


def values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_argv_has_label_memory_cap_gpu_ipc(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    s = make_spec(settings, docker_bin, tmp_path)
    argv = s.argv
    assert argv[0] == str(docker_bin) and argv[1] == "run" and "--rm" in argv
    assert values(argv, "--label") == ["cxv.job=job1"]
    assert values(argv, "--memory") == ["100g"]
    assert values(argv, "--memory-swap") == ["100g"]
    assert values(argv, "--gpus") == ["all"] and "--ipc=host" in argv
    assert values(argv, "--user") == [f"{os.getuid()}:{os.getgid()}"]
    assert argv[-4:] == ["cx-voice-swift:latest", "swift", "sft", "configs/swift/x.yaml"]
    assert s.image_id == FAKE_IMAGE_ID
    assert "CXV_CONTAINER_DIGEST=" + FAKE_IMAGE_ID in values(argv, "-e")


def test_mounts_runs_dir_same_path_and_configs_read_only(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    argv = make_spec(settings, docker_bin, tmp_path).argv
    mounts = values(argv, "-v")
    runs = settings.cxv_runs_dir
    assert f"{runs}:{runs}" in mounts and runs.is_dir()
    assert f"{tmp_path / 'repo' / 'configs'}:/workspace/configs:ro" in mounts
    assert f"{tmp_path / 'hf'}:/hf-cache" in mounts
    assert f"{settings.cxv_cache_dir / 'container'}:/cx-cache" in mounts
    assert f"CXV_RUNS_DIR={runs}" in values(argv, "-e")
    assert "USE_HF=1" in values(argv, "-e")


def test_secret_values_never_in_argv_only_names(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    argv = make_spec(settings, docker_bin, tmp_path).argv
    flat = "\n".join(argv)
    for value in SECRET_VALUES.values():
        assert value not in flat
    names = values(argv, "-e")
    for name in (
        "HF_TOKEN",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_TRACKING_USERNAME",
        "HF_ORG",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_EXPERIMENT_NAME",
        "CXV_PARENT_RUN_ID",
    ):
        assert name in names
    for name in ("CXV_PSEUDONYM_SALT", "POSTGRES_PASSWORD", "EVIL", "MLFLOW_AUTH_ADMIN_PASSWORD"):
        assert name not in names


def test_job_env_is_an_allowlist(settings: Settings) -> None:
    env = job_env(settings, BASE, "j1", EXTRA)
    assert env["HF_TOKEN"] == SECRET_VALUES["HF_TOKEN"] and env["CXV_JOB_ID"] == "j1"
    assert env["CXV_PARENT_RUN_ID"] == "parent123" and env["PATH"] == "/usr/bin"
    for leaked in ("POSTGRES_PASSWORD", "MLFLOW_AUTH_ADMIN_PASSWORD", "CXV_PSEUDONYM_SALT", "EVIL"):
        assert leaked not in env


def test_plain_job_has_no_image_and_no_docker(settings: Settings, tmp_path: Path) -> None:
    s = launch_spec(
        settings=settings,
        base=BASE,
        image=None,
        command=["nvidia-smi"],
        job_id="j",
        repo=tmp_path,
    )
    assert s.argv == ["nvidia-smi"] and s.image_id is None


def test_unresolvable_image_is_refused(
    settings: Settings, docker_bin: Path, docker_dir: Path, tmp_path: Path
) -> None:
    (docker_dir / "no_image").touch()
    with pytest.raises(LaunchError, match="cannot resolve image"):
        make_spec(settings, docker_bin, tmp_path)


def test_missing_docker_binary_is_refused(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(LaunchError):
        launch_spec(
            settings=settings,
            base={**BASE, "CXV_DOCKER_CMD": str(tmp_path / "nope")},
            image="swift",
            command=["x"],
            job_id="j",
            repo=tmp_path,
        )


def test_eval_image_runs_swift_eval_only(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    base = {**BASE, "CXV_DOCKER_CMD": str(docker_bin), "HF_HOME": str(tmp_path / "hf")}
    kw = dict(settings=settings, base=base, image="eval", job_id="j", repo=tmp_path / "repo")
    spec = launch_spec(command=["swift", "eval", "--eval_dataset", "ifeval"], **kw)  # type: ignore[arg-type]
    assert spec.argv[spec.argv.index("cx-voice-swift:eval") + 1 :][:2] == ["swift", "eval"]
    bypasses = (
        ["swift", "sft", "c.yaml"],
        ["python", "x.py"],
        ["Swift", "eval"],
        ["/usr/bin/swift", "eval"],
        ["bash", "-c", "swift eval"],
        ["env", "swift", "eval"],
        ["swift"],
        ["swift", "EVAL"],
    )
    for bad in bypasses:
        with pytest.raises(LaunchError, match="runs only `swift eval`"):
            launch_spec(command=bad, **kw)  # type: ignore[arg-type]


def test_only_swift_image_allowed(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(LaunchError, match="unknown image"):
        launch_spec(
            settings=settings, base=BASE, image="sft", command=["x"], job_id="j", repo=tmp_path
        )


def test_docker_cmd_prefix_default_and_sg() -> None:
    assert docker_prefix({}) == ["docker"]
    assert docker_argv(["docker"], ["ps", "-q"]) == ["docker", "ps", "-q"]
    prefix = docker_prefix({"CXV_DOCKER_CMD": "sg docker -c"})
    argv = docker_argv(prefix, ["run", "-e", "A=b c", "img"])
    assert argv == ["sg", "docker", "-c", "docker run -e 'A=b c' img"]


def test_fractional_memory_limit(settings: Settings, docker_bin: Path, tmp_path: Path) -> None:
    small = settings.model_copy(update={"cxv_job_mem_limit_gb": 1.5})
    assert values(make_spec(small, docker_bin, tmp_path).argv, "--memory") == ["1536m"]


def test_forwarded_tracking_vars_pass_by_name(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    from cx_voice.common.tracking import FORWARD_ENV

    names = values(make_spec(settings, docker_bin, tmp_path).argv, "-e")
    assert set(FORWARD_ENV) <= set(names)


def test_env_files_are_masked_in_the_container(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    from cx_voice.ops.launcher import launch_spec as spec_for

    repo = tmp_path / "repo"
    (repo / "secrets").mkdir(parents=True)
    (repo / "secrets" / "my.env").write_text("x")
    (repo / ".env").write_text("x")
    base = {
        **BASE,
        "CXV_DOCKER_CMD": str(docker_bin),
        "CXV_ENV_FILE": str(repo / "secrets" / "my.env"),
    }
    argv = spec_for(
        settings=settings, base=base, image="swift", command=["x"], job_id="j", repo=repo
    ).argv
    masks = values(argv, "--mount")
    assert "type=bind,source=/dev/null,target=/workspace/.env,readonly" in masks
    assert "type=bind,source=/dev/null,target=/workspace/secrets/my.env,readonly" in masks


def test_absent_env_file_is_not_masked(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    """Masking a missing path makes docker create it on the host as root (worktree .env)."""
    from cx_voice.ops.launcher import launch_spec as spec_for

    repo = tmp_path / "repo"
    repo.mkdir()
    base = {**BASE, "CXV_DOCKER_CMD": str(docker_bin), "CXV_ENV_FILE": str(repo / "none.env")}
    argv = spec_for(
        settings=settings, base=base, image="swift", command=["x"], job_id="j", repo=repo
    ).argv
    assert not values(argv, "--mount")


def test_env_symlinks_live_masked_dangling_not(tmp_path: Path) -> None:
    from cx_voice.ops.launcher import hidden_env_files

    repo = tmp_path / "repo"
    (repo / "secrets").mkdir(parents=True)
    (repo / "secrets" / "x.txt").write_text("x")
    (repo / ".env").symlink_to("secrets/x.txt")
    (repo / "gone.env").symlink_to("nowhere.env")
    root = repo.resolve()
    assert hidden_env_files(repo, {}) == [root / ".env"]
    assert hidden_env_files(repo, {"CXV_ENV_FILE": str(repo / "gone.env")}) == [root / ".env"]
    (repo / ".env").unlink()
    (repo / ".env").symlink_to("nowhere.env")  # dangling repo-root .env: the incident's path
    assert hidden_env_files(repo, {}) == []


def test_env_glob_masks_variants_and_keeps_example(tmp_path: Path) -> None:
    from cx_voice.ops.launcher import hidden_env_files

    repo = tmp_path / "repo"
    for rel in [
        ".env", ".env.local", ".env.bak", ".env.example", "deploy/serve/prod.env",
        "notes.txt", "envoy.yaml", ".git/x.env", ".venv/lib/y.env", "a/.mypy_cache/z.env",
    ]:  # fmt: skip
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("x")
    root = repo.resolve()
    got = {p.relative_to(root).as_posix() for p in hidden_env_files(repo, {})}
    assert got == {".env", ".env.local", ".env.bak", "deploy/serve/prod.env"}


def test_env_glob_missing_files_are_not_masked(tmp_path: Path) -> None:
    from cx_voice.ops.launcher import hidden_env_files

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / ".env.example").write_text("x")
    assert hidden_env_files(repo, {"CXV_ENV_FILE": str(repo / "missing.env")}) == []
    assert not (repo / ".env").exists()


def test_env_masks_reach_docker_after_the_configs_mount(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    from cx_voice.ops.launcher import launch_spec as spec_for

    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "configs" / "x.env").write_text("x")
    (repo / ".env.local").write_text("x")
    base = {**BASE, "CXV_DOCKER_CMD": str(docker_bin)}
    argv = spec_for(
        settings=settings, base=base, image="swift", command=["x"], job_id="j", repo=repo
    ).argv
    assert "type=bind,source=/dev/null,target=/workspace/.env.local,readonly" in values(
        argv, "--mount"
    )
    cfg = argv.index(f"{repo / 'configs'}:/workspace/configs:ro")
    assert argv.index("type=bind,source=/dev/null,target=/workspace/configs/x.env,readonly") > cfg


def test_env_names_case_insensitive_and_extra_patterns() -> None:
    from cx_voice.ops.launcher import is_env_file_name

    for name in [".env", ".ENV", "a.ENV", ".env.local", ".envrc", "foo.env.bak", "prod.env.gpg"]:
        assert is_env_file_name(name), name
    for name in [".env.example", ".ENV.EXAMPLE", "envoy.yaml", "env.py", "notes.txt", "dotenv"]:
        assert not is_env_file_name(name), name


def test_mask_mount_quotes_csv_fields() -> None:
    from cx_voice.ops.launcher import mask_mount

    assert mask_mount("/workspace/a:b.env") == [
        "--mount", "type=bind,source=/dev/null,target=/workspace/a:b.env,readonly"
    ]  # fmt: skip
    assert mask_mount('/workspace/a,"b".env')[1] == (
        'type=bind,source=/dev/null,"target=/workspace/a,""b"".env",readonly'
    )


@pytest.mark.parametrize("name", ["nl\nx.env", "crlf\r\nx.env", "tab\tx.env", "trail.env "])
def test_mask_mount_refuses_names_docker_would_misread(name: str) -> None:
    from cx_voice.ops.launcher import LaunchError, mask_mount

    with pytest.raises(LaunchError, match="rename it"):
        mask_mount(f"/workspace/{name}")


def test_launch_spec_refuses_a_newline_env_name(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    from cx_voice.ops.launcher import LaunchError
    from cx_voice.ops.launcher import launch_spec as spec_for

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "nl\nx.env").write_text("x")
    base = {**BASE, "CXV_DOCKER_CMD": str(docker_bin)}
    with pytest.raises(LaunchError, match="rename it"):
        spec_for(settings=settings, base=base, image="swift", command=["x"], job_id="j", repo=repo)


def test_in_repo_env_file_with_any_name_is_masked(tmp_path: Path) -> None:
    from cx_voice.ops.launcher import hidden_env_files

    repo = tmp_path / "repo"
    (repo / "secrets").mkdir(parents=True)
    (repo / "secrets" / "hf_token").write_text("x")
    got = hidden_env_files(repo, {"CXV_ENV_FILE": str(repo / "secrets" / "hf_token")})
    assert got == [repo.resolve() / "secrets" / "hf_token"]


def test_sg_prefix_names_the_docker_binary(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    from cx_voice.ops.launcher import docker_argv, docker_prefix

    argv = docker_argv(docker_prefix({"CXV_DOCKER_CMD": "sg docker -c"}), ["ps", "-aq"])
    assert argv == ["sg", "docker", "-c", "docker ps -aq"]


# The OPSD metrics plugin takes its settings path from this variable; only the CPU smoke sets it
# (scripts/gb10/smoke_opsd_tiny.py). A queued job must never get it (plugins/cxv_opsd_metrics.py).
OPSD_SETTINGS_ENV = "CXV_OPSD_METRICS_SETTINGS"


def test_opsd_settings_override_never_reaches_a_job(
    settings: Settings, docker_bin: Path, tmp_path: Path
) -> None:
    from cx_voice.ops.launcher import (
        HOST_BASE_ENV,
        JOB_PASSTHROUGH,
        capture_job_vars,
        container_env,
        settings_env,
    )

    plugin = Path(__file__).resolve().parents[2] / "plugins" / "cxv_opsd_metrics.py"
    assert f'SETTINGS_ENV = "{OPSD_SETTINGS_ENV}"' in plugin.read_text()
    assert OPSD_SETTINGS_ENV not in JOB_PASSTHROUGH
    assert OPSD_SETTINGS_ENV not in HOST_BASE_ENV
    assert OPSD_SETTINGS_ENV not in settings_env(settings)
    assert OPSD_SETTINGS_ENV not in container_env("job1", "sha256:x", ("abc", False), tmp_path)
    leak = {OPSD_SETTINGS_ENV: "/tmp/other.yaml"}
    assert OPSD_SETTINGS_ENV not in capture_job_vars(leak)
    assert OPSD_SETTINGS_ENV not in job_env(settings, {**BASE, **leak}, "job1", leak)
    base = {**BASE, **leak, "CXV_DOCKER_CMD": str(docker_bin), "HF_HOME": str(tmp_path / "hf")}
    argv = launch_spec(
        settings=settings,
        base=base,
        image="swift",
        job_id="job1",
        command=["swift", "rlhf", "configs/swift/opsd-qwen35-4b.yaml"],
        repo=tmp_path / "repo",
        extra=leak,
    ).argv
    assert OPSD_SETTINGS_ENV not in "\n".join(argv)
