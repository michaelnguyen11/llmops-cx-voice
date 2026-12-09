"""Control of the ``cx-voice-serve`` Compose project around GPU jobs (ADR-011).

A served model and a training job cannot share the unified memory, so the queue worker stops
serve before a job and starts it again afterwards, only if the MLflow alias ``uat`` exists.
Everything runs at user level through ``deploy/serve/ctl.sh`` (no sudo).
"""

from __future__ import annotations

import socket
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

from cx_voice.ops.launcher import Runner, clean_env, docker_argv, docker_prefix

COMPOSE_PROJECT = "cx-voice-serve"
CTL = Path("deploy") / "serve" / "ctl.sh"


class ServeError(RuntimeError):
    """Serve could not be stopped or checked; the queue refuses the job."""


class ServeControl(Protocol):
    def stop(self) -> None: ...
    def start(self) -> None: ...
    def port_busy(self) -> bool: ...


def tcp_port_busy(host: str, port: int, timeout: float = 2.0) -> bool:
    """True if something accepts connections (or hangs) on ``host:port``."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except TimeoutError:
        return True  # a listener that does not answer still holds the port
    except OSError:
        return False


class ComposeServe:
    """Real ``ServeControl``: ``ctl.sh down|up``, verified with ``docker ps`` and a port probe."""

    def __init__(
        self,
        repo: Path,
        environ: Mapping[str, str],
        port: int,
        host: str = "127.0.0.1",
        run: Runner = subprocess.run,
        probe: Callable[[str, int], bool] = tcp_port_busy,
    ) -> None:
        self._repo, self._environ, self._run = repo, dict(environ), run
        self._host, self._port, self._probe = host, port, probe

    def _ctl(self, mode: str) -> None:
        try:
            self._run(
                [str(self._repo / CTL), mode],
                check=True, capture_output=True, text=True, env=self._environ, timeout=600,
            )  # fmt: skip
        except subprocess.CalledProcessError as exc:
            tail = (exc.stderr or "").strip().splitlines()[-1:] or ["no output"]
            raise ServeError(f"ctl.sh {mode} failed: {tail[0]}") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise ServeError(f"ctl.sh {mode} failed: {type(exc).__name__}") from exc

    def _containers(self) -> str:
        args = ["ps", "-aq", "--filter", f"label=com.docker.compose.project={COMPOSE_PROJECT}"]
        argv = docker_argv(docker_prefix(self._environ), args)
        try:
            out = self._run(
                argv, check=True, capture_output=True, text=True, timeout=30, env=clean_env()
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ServeError(f"cannot list serve containers: {type(exc).__name__}") from exc
        return str(out.stdout).strip()

    def stop(self) -> None:
        """Down, then verify no serve container is left."""
        self._ctl("down")
        if self._containers():
            raise ServeError(f"{COMPOSE_PROJECT} container still present after down")

    def start(self) -> None:
        self._ctl("up")

    def port_busy(self) -> bool:
        return self._probe(self._host, self._port)
