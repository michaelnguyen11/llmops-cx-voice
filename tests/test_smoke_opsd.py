"""Pre-probe gate (task 3.1): the tiny OPSD smoke, ``swift rlhf`` GKD in the swift image.

``uv run pytest -m smoke tests/test_smoke_opsd.py`` runs ``scripts/gb10/smoke_opsd_tiny.py`` in
``cx-voice-swift:latest`` with THIS checkout mounted read-only at ``/workspace`` (not the queue
worker's; all writes go to the pytest work dir), the HF cache read-only, no network and the repo's
env files masked (as the queue does). The script runs a small KL probe (``kl_every: 1``,
``probe_n: 2``, ``gen_batch: 2``) through ``CXV_OPSD_METRICS_SETTINGS``, so nothing under
``configs/`` is replaced. CPU only (``use_vllm`` off). It also runs
``tests/test_opsd_metrics_plugin.py`` inside the image (the torch / Qwen3.5 tests skip on the
host), with the host's pure-Python pytest mounted read-only (the image has none).

This runs outside the queue, so outside its memory watchdog, and a ``--memory`` cap is not proven
to hold on the GB10's unified memory (docs/runbooks/queue-and-watchdog.md). Every container start
is therefore refused (the test fails) while a queue job is running: a container labelled
``cxv.job`` (``ops/launcher.py`` ``JOB_LABEL``) or a ``job.json`` in status ``running`` under the
queue spool (``ops/queue.py``).

The GPU variant (colocate vLLM) is a ``cxv queue`` job, never a direct ``docker run --gpus`` here
(docs/runbooks/gb10-notes.md "Pre-probe gate"). Docker comes from ``CXV_DOCKER_CMD`` (``sg docker
-c`` without the docker group). Without docker or the image the tests skip, unless
``CXV_SMOKE_REQUIRED=1`` (the gate command), which makes that a failure.
"""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import suppress
from importlib.metadata import distribution
from pathlib import Path
from typing import NoReturn

import pytest

from cx_voice.common.env import SettingsError, load_settings
from cx_voice.ops.launcher import (
    IMAGES,
    JOB_LABEL,
    docker_argv,
    docker_prefix,
    hf_cache_dir,
    hidden_env_files,
    mask_mount,
)
from cx_voice.ops.queue import RUNNING

pytestmark = pytest.mark.smoke

REPO = Path(__file__).resolve().parents[1]
IMAGE = IMAGES["swift"]
MEM_LIMIT = "16g"  # a cap for a runaway smoke; not proven on unified memory, hence the idle check
TIMEOUT_S = 1800
REQUIRED_ENV = "CXV_SMOKE_REQUIRED"
PLUGIN_TESTS = "tests/test_opsd_metrics_plugin.py"
QWEN35_TEST = f"{PLUGIN_TESTS}::test_completion_logits_qwen35_after_generate"
# Pure-Python distributions pytest needs that the image lacks (it has packaging and pygments).
# Every top-level entry they install (packages, ``py.py``, ``*.dist-info``: pytest reads pluggy's
# metadata) is mounted read-only from the host venv (same CPython 3.12 as the image).
HOST_PYTEST_DISTS = ("pytest", "pluggy", "iniconfig")


def host_pytest_entries() -> dict[str, Path]:
    out = {}
    for name in HOST_PYTEST_DISTS:
        dist = distribution(name)
        for top in {f.parts[0] for f in dist.files or [] if f.parts[0] != ".."}:
            out[top] = Path(str(dist.locate_file(top)))
    return out


def _docker(args: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
    argv = docker_argv(docker_prefix(os.environ), args)
    return subprocess.run(argv, capture_output=True, text=True, **kw)  # type: ignore[call-overload,no-any-return]


def _unavailable(msg: str) -> NoReturn:
    """Skip, or fail when the gate is required (``CXV_SMOKE_REQUIRED=1``)."""
    if os.environ.get(REQUIRED_ENV) == "1":
        pytest.fail(f"{msg} ({REQUIRED_ENV}=1)")
    pytest.skip(msg)


@pytest.fixture(scope="module")
def image() -> str:
    try:
        r = _docker(["image", "inspect", "--format", "{{.Id}}", IMAGE], timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        _unavailable(f"docker unavailable: {exc}")
    if r.returncode != 0:
        _unavailable(f"{IMAGE} not available (scripts/gb10/install-ms-swift.sh)")
    return IMAGE


def _queue_roots() -> set[Path]:
    """Queue spool roots (``CXV_CACHE_DIR``) to check: the settings' value and the default."""
    roots = {Path(os.environ.get("CXV_CACHE_DIR") or "~/.cache/cx-voice").expanduser()}
    with suppress(SettingsError):  # no .env here: the default above is the worker's without one
        roots.add(load_settings().cxv_cache_dir)
    return roots


def queue_busy() -> list[str]:
    """Why the GB10 is not free for an unwatched container (empty list = idle)."""
    reasons = []
    try:
        r = _docker(["ps", "-q", "--filter", f"label={JOB_LABEL}"], timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"cannot list containers: {exc}"]
    if r.returncode != 0:
        return [f"cannot list containers: {r.stderr.strip()[:200]}"]
    if r.stdout.split():
        reasons.append(f"queue job container(s) running (label {JOB_LABEL}): {r.stdout.split()}")
    for root in sorted(_queue_roots()):
        for path in sorted((root / "queue" / "jobs").glob("*/job.json")):
            try:
                status = json.loads(path.read_text()).get("status")
            except (OSError, ValueError):
                continue
            if status == RUNNING:
                reasons.append(f"queue job {path.parent.name} is {RUNNING} ({path})")
    return reasons


def _base_args(work: Path) -> list[str]:
    """``docker run`` options shared by both in-image steps: no network, no GPU, this checkout
    read-only, HF cache read-only, env files masked, writes only under ``work`` (``/smoke``)."""
    busy = queue_busy()
    if busy:
        pytest.fail(
            "refused: the smoke runs outside the queue watchdog; wait until the queue is idle:\n"
            + "\n".join(busy)
        )
    (work / "home").mkdir(exist_ok=True)
    masks = [
        a
        for p in hidden_env_files(REPO, os.environ)
        for a in mask_mount(f"/workspace/{p.relative_to(REPO.resolve())}")
    ]
    return [
        "run", "--rm", "--network", "none",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--memory", MEM_LIMIT, "--memory-swap", MEM_LIMIT,
        "-e", "HF_HOME=/hf-cache", "-e", "HF_HUB_OFFLINE=1", "-e", "USE_HF=1",
        "-e", "HOME=/smoke/home", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO}:/workspace:ro",
        "-v", f"{hf_cache_dir(os.environ)}:/hf-cache:ro",
        "-v", f"{work}:/smoke",
        *masks,
        "-w", "/workspace",
    ]  # fmt: skip


def _run(
    image: str, work: Path, rows: str, teacher: str = "dynamic"
) -> subprocess.CompletedProcess[str]:
    args = [
        *_base_args(work),
        image,
        "python", "scripts/gb10/smoke_opsd_tiny.py",
        "--mode", "cpu", "--rows", rows, "--teacher", teacher, "--work", "/smoke/run",
    ]  # fmt: skip
    return _docker(args, timeout=TIMEOUT_S)


def _report(r: subprocess.CompletedProcess[str]) -> str:
    lines = (r.stdout + r.stderr).splitlines()
    keep = [ln for ln in lines if ln.startswith("smoke:") or "Error" in ln]
    return "\n".join(keep[-20:] + ["--- tail ---", *lines[-40:]])


def test_plugin_tests_in_image(image: str, tmp_path: Path) -> None:
    """``tests/test_opsd_metrics_plugin.py`` in the image: the torch helpers, the probe end to end
    and the Qwen3.5 regression (``test_completion_logits_qwen35_after_generate``) skip on the
    host; here none may skip."""
    pylib = [a for n, p in host_pytest_entries().items() for a in ("-v", f"{p}:/hostpy/{n}:ro")]
    args = [
        *_base_args(tmp_path),
        *pylib,
        "-e", "PYTHONPATH=/hostpy",
        image,
        "python", "-m", "pytest", "-p", "no:cacheprovider", "--noconftest", "-rA",
        "--basetemp", "/smoke/pytest", PLUGIN_TESTS,
    ]  # fmt: skip
    r = _docker(args, timeout=TIMEOUT_S)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-6000:]
    assert f"PASSED {QWEN35_TEST}" in out, out[-6000:]
    assert "SKIPPED" not in out, out[-6000:]


def test_opsd_smoke_voice_rows(image: str, tmp_path: Path) -> None:
    """2 GKD steps, KL probe at start (~0, checked) and every step, completion metrics logged."""
    r = _run(image, tmp_path, "voice")
    assert r.returncode == 0 and "smoke: PASS" in r.stdout, _report(r)


def test_opsd_smoke_fixed_teacher(image: str, tmp_path: Path) -> None:
    """Task 3.1: gkd with ``teacher_model`` + ``teacher_adapters`` (a separate frozen teacher,
    swift/pipelines/train/rlhf.py:85-112) for 2 steps on voice rows, CPU. The GPU variant (colocate
    vLLM, the report of ``smoke: ... peak RSS``) is a queue job, see docs/runbooks/train-run.md."""
    r = _run(image, tmp_path, "voice", "fixed")
    assert r.returncode == 0 and "smoke: PASS" in r.stdout, _report(r)
    assert "peak RSS" in r.stdout, _report(r)


MIXED_BATCH_GAP = (
    "ms-swift 93e0f54: a micro-batch mixing teacher_prompt rows with a base row encodes a teacher "
    "view for every sample (swift/rlhf_trainers/gkd_helpers.py:65-76); the base row has "
    "teacher_messages=None (swift/rl_core/data.py:97-98,117) and "
    "replace_assistant_response_with_ids fails (swift/rlhf_trainers/utils.py:903). The plain OPSD "
    "run feeds opsd/base.jsonl too (cx_voice/train/run.py file_plan)."
)


def test_opsd_smoke_mixed_rows(image: str, tmp_path: Path) -> None:
    """One voice row plus one opsd/base.jsonl-style row at batch 2, so every batch is mixed.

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
    assert r.returncode != 0, (
        "mixed rows now pass: drop the known-gap expectation (gb10-notes.md); bumping MSWIFT_PIN "
        "then lifts the MIXED_BASE_BROKEN refusal in cx_voice/train/swift_compat.py"
    )
    pytest.fail("mixed rows failed for another reason than the known gap:\n" + _report(r))
