"""Fakes for the `cxv serve set-stage` tests: tracker, Hub, queue, serve and HTTP, in memory."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from cx_voice.common.tracking import PromotionRefused, TrackingServerError, VersionInfo
from cx_voice.ops.queue import DONE, RUNNING, Job

REPO = "acme/cx-voice-qwen35-4b"
SHA = "c" * 40
OLD_SHA = "9" * 40
PREFIX = "<think>\n\n</think>\n\n"  # swift deploy echoes it with thinking off
REPLY = "Please open the licensing page of your MetaDefender Core console and re-enter the key."


class Events:
    def __init__(self) -> None:
        self.log: list[str] = []

    def add(self, name: str) -> None:
        self.log.append(name)


class StageTracker:
    def __init__(self, ev: Events) -> None:
        self.ev = ev
        self.server_ok = True
        self.refuse: str | None = None
        self.fail_alias: Exception | None = None
        self.aliases: dict[str, str] = {"uat": "6"}
        self.versions: dict[str, VersionInfo] = {
            "6": VersionInfo("m", "6", {"hub_tag": "v1", "hub_repo": REPO,
                                        "hub_model_revision": OLD_SHA}, "r6"),
            "7": VersionInfo("m", "7", {"hub_tag": "v2", "hub_repo": REPO,
                                        "hub_model_revision": SHA,
                                        "cxv.filter_version": "of-7"}, "r7"),
        }  # fmt: skip
        self.runs: dict[str, dict[str, Any]] = {}

    def check_server(self, timeout_s: int = 10) -> None:
        if not self.server_ok:
            raise TrackingServerError("tracking server not usable")

    def find_versions_by_tag(self, base: str, key: str, value: str) -> list[int]:
        return [int(v) for v, i in self.versions.items() if i.tags.get(key) == value]

    def get_version(self, base: str, version: str) -> VersionInfo:
        return self.versions[version]

    def get_alias(self, base: str, alias: str) -> str | None:
        return self.aliases.get(alias)

    def check_promotable(self, base: str, version: str, alias: str) -> None:
        self.ev.add("check")
        if self.refuse:
            raise PromotionRefused(self.refuse)

    def set_alias(self, base: str, alias: str, version: str, *, caller: str) -> None:
        self.ev.add(f"alias:{alias}")
        assert caller == "serve"
        if self.fail_alias:
            raise self.fail_alias
        self.aliases[alias] = version

    def experiment_id(self) -> str:
        return "1"

    def create_child_run(
        self, name: str, parent_run_id: str | None = None, tags: Mapping[str, str] | None = None
    ) -> str:
        run_id = f"run{len(self.runs) + 1}"
        self.runs[run_id] = {"name": name, "tags": dict(tags or {}), "params": {}, "metrics": {},
                             "status": "RUNNING"}  # fmt: skip
        return run_id

    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None:
        self.runs[run_id]["tags"].update(tags)

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        self.runs[run_id]["params"].update(params)

    def log_metrics(self, run_id: str, metrics: Mapping[str, float], step: int = 0) -> None:
        self.runs[run_id]["metrics"].update(metrics)

    def finish_run_if_running(self, run_id: str) -> bool:
        self.runs[run_id]["status"] = "FINISHED"
        return True

    def fail_run_if_running(self, run_id: str) -> bool:
        self.runs[run_id]["status"] = "FAILED"
        return True


class StageHub:
    def __init__(self) -> None:
        self.files = ["README.md", "merged/config.json", "merged/model-00001.safetensors",
                      "adapter/adapter_config.json"]  # fmt: skip
        self.tags = {"v1": OLD_SHA, "v2": SHA}

    def list_files(self, repo_id: str, repo_type: str, revision: str) -> list[str]:
        return list(self.files)

    def resolve_revision(self, repo_id: str, repo_type: str, revision: str) -> str:
        return self.tags[revision]


class StageQueue:
    def __init__(self, ev: Events) -> None:
        self.ev = ev
        self.jobs: list[Job] = []

    @contextmanager
    def hold_claims(self) -> Iterator[None]:
        self.ev.add("lock")
        try:
            yield
        finally:
            self.ev.add("unlock")

    def list(self) -> list[Job]:
        return list(self.jobs)

    def add(self, status: str) -> None:
        self.jobs.append(Job(job_id="j1", command=["x"], status=status))


class StageServe:
    def __init__(self, ev: Events) -> None:
        self.ev = ev
        self.fail_start_at: int | None = None
        self.starts = 0

    def stop(self) -> None:
        self.ev.add("stop")

    def start(self) -> None:
        self.starts += 1
        self.ev.add("start")
        if self.fail_start_at == self.starts:
            raise RuntimeError("ctl.sh up failed")

    def port_busy(self) -> bool:
        return False


class StageHttp:
    def __init__(self, ev: Events, serve: StageServe) -> None:
        self.ev = ev
        self.serve = serve
        self.not_ready_polls = 0
        self.never_ready = False  # the new model (start 1) never answers
        self.rollback_never_ready = False  # the restored model (start 2) never answers
        self.reply: Any = PREFIX + REPLY
        self.status = 200
        self.posts: list[dict[str, Any]] = []
        self.polls = 0

    def request(
        self, method: str, url: str, body: Mapping[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        if method == "GET":
            self.polls += 1
            down = (self.never_ready and self.serve.starts == 1) or (
                self.rollback_never_ready and self.serve.starts == 2
            )
            if down or self.polls <= self.not_ready_polls:
                raise ConnectionRefusedError("down")
            self.ev.add("ready")
            return 200, {"data": [{"id": "cx-voice-uat"}]}
        self.ev.add("smoke")
        assert body is not None
        self.posts.append(dict(body))
        if self.status != 200:
            return self.status, None
        return 200, {"choices": [{"message": {"content": self.reply}}]}


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


DONE_STATUS = DONE
RUNNING_STATUS = RUNNING
