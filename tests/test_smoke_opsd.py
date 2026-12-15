"""Pre-probe gate (task 3.1): the tiny OPSD smoke, ``swift rlhf`` GKD in the swift image.

``uv run pytest -m smoke tests/test_smoke_opsd.py`` runs ``scripts/gb10/smoke_opsd_tiny.py`` in
``cx-voice-swift:latest`` with THIS checkout mounted at ``/workspace`` (not the queue worker's), the
HF cache read-only, no network and the repo's env files masked (as the queue does). The OPSD metrics
settings are replaced by a small probe (``kl_every: 1``, ``probe_n: 2``, ``gen_batch: 2``) mounted
over ``configs/train/opsd-metrics.yaml``. CPU by default (``use_vllm`` off); ``CXV_SMOKE_GPU=1``
runs the config's colocate vLLM on the GPU (a GPU job: only with the queue idle and
``cx-voice-serve`` stopped; docs/runbooks/gb10-notes.md "Pre-probe gate"). Docker comes from
``CXV_DOCKER_CMD`` (``sg docker -c`` without the docker group). Skipped without docker or the image.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from cx_voice.ops.launcher import (
    IMAGES,
    docker_argv,
    docker_prefix,
    hf_cache_dir,
    hidden_env_files,
    mask_mount,
)

pytestmark = pytest.mark.smoke

REPO = Path(__file__).resolve().parents[1]
IMAGE = IMAGES["swift"]
GPU = os.environ.get("CXV_SMOKE_GPU") == "1"
MEM_LIMIT = "48g" if GPU else "16g"  # unified memory: a runaway smoke must not hang the GB10
TIMEOUT_S = 1800
SETTINGS = """\
kl_every: 1
kl_at_start: true
probe_n: 2
probe_file: null
gen_batch: 2
seed: 1234
slop_phrases: resources/slop_phrases.txt
"""


def _docker(args: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
    argv = docker_argv(docker_prefix(os.environ), args)
    return subprocess.run(argv, capture_output=True, text=True, **kw)  # type: ignore[call-overload,no-any-return]


@pytest.fixture(scope="module")
def image() -> str:
    try:
        r = _docker(["image", "inspect", "--format", "{{.Id}}", IMAGE], timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"docker unavailable: {exc}")
    if r.returncode != 0:
        pytest.skip(f"{IMAGE} not available (scripts/gb10/install-ms-swift.sh)")
    return IMAGE


def _run(image: str, work: Path, rows: str) -> subprocess.CompletedProcess[str]:
    settings = work / "opsd-metrics.yaml"
    settings.write_text(SETTINGS)
    (work / "home").mkdir()
    masks = [
        a
        for p in hidden_env_files(REPO, os.environ)
        for a in mask_mount(f"/workspace/{p.relative_to(REPO.resolve())}")
    ]
    gpu = ["--gpus", "all", "--ipc=host"] if GPU else []
    args = [
        "run", "--rm", "--network", "none", *gpu,
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--memory", MEM_LIMIT, "--memory-swap", MEM_LIMIT,
        "-e", "HF_HOME=/hf-cache", "-e", "HF_HUB_OFFLINE=1", "-e", "USE_HF=1",
        "-e", "HOME=/smoke/home", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO}:/workspace",
        "-v", f"{REPO / 'configs'}:/workspace/configs:ro",
        "-v", f"{settings}:/workspace/configs/train/opsd-metrics.yaml:ro",
        "-v", f"{hf_cache_dir(os.environ)}:/hf-cache:ro",
        "-v", f"{work}:/smoke",
        *masks,
        "-w", "/workspace",
        image,
        "python", "scripts/gb10/smoke_opsd_tiny.py",
        "--mode", "gpu" if GPU else "cpu", "--rows", rows, "--work", "/smoke/run",
    ]  # fmt: skip
    return _docker(args, timeout=TIMEOUT_S)


def _report(r: subprocess.CompletedProcess[str]) -> str:
    lines = (r.stdout + r.stderr).splitlines()
    keep = [ln for ln in lines if ln.startswith("smoke:") or "Error" in ln]
    return "\n".join(keep[-20:] + ["--- tail ---", *lines[-40:]])


def test_opsd_smoke_voice_rows(image: str, tmp_path: Path) -> None:
    """2 GKD steps, KL probe at start and every step, completion metrics logged."""
    r = _run(image, tmp_path, "voice")
    assert r.returncode == 0 and "smoke: PASS" in r.stdout, _report(r)


MIXED_BATCH_GAP = (
    "ms-swift 93e0f54: a micro-batch mixing teacher_prompt rows with a base row encodes a teacher "
    "view for every sample (swift/rlhf_trainers/gkd_helpers.py:65-76); the base row has "
    "teacher_messages=None (swift/rl_core/data.py:97-98,117) and "
    "replace_assistant_response_with_ids fails (swift/rlhf_trainers/utils.py:903). The plain OPSD "
    "run feeds opsd/base.jsonl too (cx_voice/train/run.py:298)."
)


def test_opsd_smoke_mixed_rows(image: str, tmp_path: Path) -> None:
    """Voice rows plus one opsd/base.jsonl-style row, the plain OPSD data shape.

    Expected to fail on the known ms-swift gap (``MIXED_BATCH_GAP``) and nothing else: any other
    failure fails the test, and a pass fails it too, so the gate is updated when ms-swift (or the
    recipe) changes.
    """
    r = _run(image, tmp_path, "mixed")
    out = r.stdout + r.stderr
    if (
        r.returncode != 0
        and "replace_assistant_response_with_ids" in out
        and ("'NoneType' object is not reversible" in out)
    ):
        pytest.xfail(MIXED_BATCH_GAP)
    assert r.returncode != 0, "mixed rows now pass: drop the known-gap expectation (gb10-notes.md)"
    pytest.fail("mixed rows failed for another reason than the known gap:\n" + _report(r))
