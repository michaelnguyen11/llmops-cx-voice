"""Launcher smoke test (task 0.5). Run inside a container job on the GB10:

    cxv queue submit --image opd -- python -m pytest -m smoke -s -p no:cacheprovider tests/smoke
"""

import os
from pathlib import Path

import pytest

pytestmark = [pytest.mark.smoke, pytest.mark.gpu]


def test_runs_as_worker_user_with_launcher_env() -> None:
    assert os.getuid() != 0
    assert os.environ["CXV_JOB_ID"]
    assert os.environ["CXV_CONTAINER_DIGEST"].startswith("sha256:")
    assert os.environ["CXV_GIT_DIRTY"] in ("0", "1") and os.environ["CXV_GIT_COMMIT"]
    for name in ("HOME", "HF_HOME", "UNSLOTH_COMPILE_LOCATION", "CXV_CACHE_DIR"):
        assert os.environ[name].startswith(("/cx-cache", "/hf-cache")), name


def test_no_server_side_secrets() -> None:
    banned = {"POSTGRES_PASSWORD", "MLFLOW_AUTH_ADMIN_USERNAME", "MLFLOW_AUTH_ADMIN_PASSWORD"}
    banned |= {"MLFLOW_FLASK_SERVER_SECRET_KEY", "CXV_PSEUDONYM_SALT"}
    assert not banned & set(os.environ)


def test_cache_writable_and_gpu_visible() -> None:
    probe = Path(os.environ["HOME"]) / "probe"
    probe.mkdir(parents=True, exist_ok=True)
    probe.rmdir()
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()
