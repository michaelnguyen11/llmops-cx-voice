"""Session-wide test isolation."""

from __future__ import annotations

import pytest

from cx_voice.common.env import CONTEXT_ENV


@pytest.fixture(autouse=True)
def _no_run_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's ``CXV_SESSION`` / ``CXV_TASK`` / ``CXV_PR`` never reach a test run."""
    for var in CONTEXT_ENV:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _no_live_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    """The host-memory preflight (R.11) never reads the developer's real queue in a test."""
    from cx_voice.ops import hostmem

    monkeypatch.setattr(hostmem, "running_job", lambda root, alive=None: None)
