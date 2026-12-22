"""The formatter's tool history encodes in the pinned ms-swift: every result is in the prompt and
only the reply is trained (task 1.6). ``uv run pytest -m smoke tests/test_smoke_tool_history.py``.

CPU only, no network, about 20 s; needs docker, the swift image and the cached tokenizer.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from test_smoke_opsd import image as image

from cx_voice.common.schemas import Turn
from cx_voice.data.format import history_messages
from cx_voice.ops.launcher import docker_argv, docker_prefix, hf_cache_dir

pytestmark = pytest.mark.smoke

MODEL = "Qwen/Qwen3.5-4B"
REPLY = "The refund is in."
SCRIPT = f"""
import json, sys
from swift import get_processor, get_template
t = get_template(get_processor({MODEL!r}, use_hf=True), enable_thinking=False,
                 loss_scale="last_round")
t.set_mode("train")
for line in open("/in/rows.jsonl"):
    e = t.encode(json.loads(line))
    dec = t.tokenizer.decode
    print("ROW" + json.dumps({{"text": dec(e["input_ids"]),
                              "loss": dec([x for x in e["labels"] if x != -100])}}))
"""


def _tool(text: str, name: str, *values: str) -> Turn:
    return Turn(role="tool", text=text, action={"name": name, "values": list(values)})


def test_every_tool_result_is_encoded_and_only_the_reply_is_trained(
    image: str,  # noqa: F811 (the fixture)
    tmp_path: Path,
) -> None:
    ask, hold = Turn(role="customer", text="Refund me"), Turn(role="agent", text="One moment.")
    first = _tool("Account found.", "pull-up-account", "Ann Lee")
    second = _tool("Refund of $54 made.", "offer-refund", "54")
    histories = [
        [ask, second],
        [ask, first, second],
        [ask, hold, first],
        [ask, first, hold, second],
    ]
    with (tmp_path / "rows.jsonl").open("w") as f:
        for turns in histories:
            msgs = [m.model_dump() for m in history_messages(turns)]
            f.write(
                json.dumps({"messages": [*msgs, {"role": "assistant", "content": REPLY}]}) + "\n"
            )
    args = ["run", "--rm", "--network", "none", "--memory", "8g", "-e", "HF_HUB_OFFLINE=1"]
    args += [
        "-e",
        "CUDA_VISIBLE_DEVICES=",
        "-v",
        f"{hf_cache_dir(os.environ)}:/root/.cache/huggingface:ro",
    ]
    args += ["-v", f"{tmp_path}:/in:ro", "--entrypoint", "python", image, "-c", SCRIPT]
    res = subprocess.run(
        docker_argv(docker_prefix(os.environ), args), capture_output=True, text=True, timeout=300
    )
    assert res.returncode == 0, res.stderr[-2000:]
    rows = [json.loads(x[3:]) for x in res.stdout.splitlines() if x.startswith("ROW")]
    assert len(rows) == len(histories)
    for turns, row in zip(histories, rows, strict=True):
        for t in turns:
            assert t.text in row["text"]
            assert t.text not in row["loss"]
        assert "<tool_call>" not in row["loss"]
        assert row["loss"].replace("<think>\n\n</think>\n\n", "").startswith(REPLY)
