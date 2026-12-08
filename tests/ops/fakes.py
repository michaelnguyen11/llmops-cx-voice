"""Plain helpers shared by the ops tests (fake docker script, meminfo writer, fake serve)."""

from __future__ import annotations

from pathlib import Path

GIB_KB = 1024 * 1024
FAKE_IMAGE_ID = "sha256:fakeimageid"
SECRET_VALUES = {
    "HF_TOKEN": "hf_secret_token_value",
    "MLFLOW_TRACKING_PASSWORD": "mlflow_pw_value",
    "CXV_PSEUDONYM_SALT": "salt_value",
    "POSTGRES_PASSWORD": "pg_pw_value",
}

DOCKER_SCRIPT = """#!/usr/bin/env bash
# Fake docker. State dir: {d}. Records what it was asked to do.
d="{d}"
case "$1 $2" in
  "image inspect")
    [[ -e "$d/no_image" ]] && exit 1
    echo "{image_id}" ;;
  "ps -q"|"ps -aq")
    case "$*" in
      *cxv.job=*) [[ -e "$d/containers" ]] && cat "$d/containers" ;;
      *compose.project*) [[ -e "$d/serve_containers" ]] && cat "$d/serve_containers" ;;
    esac
    exit 0 ;;
  "kill "*) echo "$*" >> "$d/kills" ;;
  "run "*) printf '%s\\n' "$@" > "$d/run_argv"; env > "$d/run_env" ;;
  *) echo "$*" >> "$d/other" ;;
esac
exit 0
"""


def write_meminfo(path: Path, available_gb: float, total_gb: float = 128.0) -> Path:
    path.write_text(
        f"MemTotal:       {int(total_gb * GIB_KB)} kB\n"
        f"MemFree:        1 kB\n"
        f"MemAvailable:   {int(available_gb * GIB_KB)} kB\n"
    )
    return path


class FakeServe:
    """ServeControl fake. ``flag`` exists while serve is 'stopped' (jobs can check it)."""

    def __init__(self, flag: Path, busy: bool = False, stop_error: str | None = None) -> None:
        self.flag, self.busy, self.stop_error = flag, busy, stop_error
        self.events: list[str] = []

    def stop(self) -> None:
        self.events.append("stop")
        if self.stop_error:
            raise RuntimeError(self.stop_error)
        self.flag.touch()

    def start(self) -> None:
        self.events.append("start")
        self.flag.unlink(missing_ok=True)

    def port_busy(self) -> bool:
        return self.busy
