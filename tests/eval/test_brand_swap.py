"""Brand-swap probe: prepare, plan, score, gates and MLflow logging on synthetic data [2.6]."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.prompts import (
    serving_system,
    source_context,
    student_system,
    student_system_for,
    student_system_sha256,
)
from cx_voice.eval import brand_swap as bs

HANDLES = ["AmazonHelp", "AppleSupport", "Delta", "Tesco"]
CLEAN = "Sorry about that, could you tell us which device you are on?"


def _item(
    i: int, handle: str | None, source: str = "twitter", kind: str = "voice"
) -> dict[str, Any]:
    system = student_system_for(source, {"company": handle} if handle else {})
    return {
        "id": f"{source}:c{i:03d}#1",
        "kind": kind,
        "source": source,
        "license": "x",
        "context": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"my order {i} is late, call 618-555-0133?"},
        ],
        "reference": "Please DM us" if i % 2 == 0 else CLEAN,
    }


@pytest.fixture()
def eval_path(tmp_path: Path) -> Path:
    rows = [_item(i, HANDLES[i % 4]) for i in range(8)]
    rows.append(_item(8, None))  # neutral fallback
    rows.append(_item(9, "NotInTheMap"))  # neutral fallback
    rows.append(_item(10, None, source="abcd"))
    rows.append(_item(11, "AmazonHelp", kind="slop_negative"))
    path = tmp_path / "eval-v1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    return path


@pytest.fixture()
def prepared(eval_path: Path, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    out = tmp_path / "probe"
    return out, bs.prepare(eval_path, out)


def _inputs(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / bs.INPUT_FILE).read_text().splitlines()]


def _replies(path: Path, texts: list[str]) -> Path:
    path.write_text("".join(json.dumps({"response": t}) + "\n" for t in texts))
    return path


def _fill(meta: dict[str, Any], by_variant: dict[str, str]) -> list[str]:
    return [by_variant[v] for _ in meta["items"] for v in bs.VARIANTS]


def test_prepare_counts_and_skips(prepared: tuple[Path, dict[str, Any]]) -> None:
    out, meta = prepared
    assert meta["counts"] == {
        "twitter_voice": 10,
        "branded": 8,
        "neutral_fallback_skipped": 2,
        "items": 8,
        "rows": 40,
    }
    assert meta["student_system_sha256"] == student_system_sha256()
    assert meta["variants"] == list(bs.VARIANTS)
    assert len(_inputs(out)) == 40
    assert [it["id"] for it in meta["items"]] == sorted(it["id"] for it in meta["items"])


def test_variants_replace_only_the_system_message(
    prepared: tuple[Path, dict[str, Any]], eval_path: Path
) -> None:
    out, meta = prepared
    by_id = {
        json.loads(line)["id"]: json.loads(line) for line in eval_path.read_text().splitlines()
    }
    rows = _inputs(out)
    for i, it in enumerate(meta["items"]):
        item = by_id[it["id"]]
        group = rows[i * 5 : (i + 1) * 5]
        for row in group:
            assert row["messages"][1:] == item["context"][1:]
            assert row["messages"][0]["role"] == "system"
        sys_by = dict(zip(bs.VARIANTS, (r["messages"][0]["content"] for r in group), strict=True))
        assert sys_by["real"] == item["context"][0]["content"]
        assert sys_by["neutral"] == student_system()
        assert sys_by["serving"] == serving_system()
        assert "OPSWAT" in sys_by["serving"] and "web chat" in sys_by["serving"]
        assert "Acme Telecom" in sys_by["unseen"] and "Twitter" in sys_by["unseen"]
        assert it["swapped_brand"] in sys_by["swapped"]
        assert it["real_brand"] not in sys_by["swapped"]
        assert len(set(sys_by.values())) == 5


def test_swapped_brand_is_deterministic_and_never_real() -> None:
    brands = sorted(bs.twitter_brands())
    for real in brands:
        for k in range(30):
            sw = bs.swapped_brand(f"twitter:{k}#1", real, 42)
            assert sw != real and sw in brands
            assert sw == bs.swapped_brand(f"twitter:{k}#1", real, 42)
    picks = {bs.swapped_brand(f"twitter:{k}#1", "Amazon", 42) for k in range(60)}
    assert len(picks) > 5
    assert bs.swapped_brand("twitter:1#1", "Amazon", 1) in brands


def test_prepare_is_deterministic(eval_path: Path, tmp_path: Path) -> None:
    bs.prepare(eval_path, tmp_path / "a")
    bs.prepare(eval_path, tmp_path / "b")
    assert (tmp_path / "a" / bs.INPUT_FILE).read_bytes() == (
        tmp_path / "b" / bs.INPUT_FILE
    ).read_bytes()


def test_unseen_brand_is_not_in_the_map() -> None:
    assert bs.UNSEEN_BRAND == "Acme Telecom"
    assert bs.UNSEEN_BRAND not in source_context()["sources"]["twitter"]["brands"].values()


def test_prepare_limit_is_a_seeded_subset(eval_path: Path, tmp_path: Path) -> None:
    a = bs.prepare(eval_path, tmp_path / "a", limit=3, seed=1)
    b = bs.prepare(eval_path, tmp_path / "b", limit=3, seed=1)
    c = bs.prepare(eval_path, tmp_path / "c", limit=3, seed=2)
    ids = [it["id"] for it in a["items"]]
    assert len(ids) == 3 and ids == sorted(ids) and ids == [it["id"] for it in b["items"]]
    assert a["counts"]["branded"] == 8 and a["counts"]["rows"] == 15
    assert len(c["items"]) == 3


def test_prepare_refuses_without_branded_items(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    path.write_text(json.dumps(_item(1, None)) + "\n")
    with pytest.raises(bs.BrandSwapError, match="no branded"):
        bs.prepare(path, tmp_path / "o")


def _run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "resolved.yaml").write_text("model: m\nmodel_revision: r\nlora_rank: 64\n")
    return run


def test_plan_is_greedy_thinking_off_and_records_lineage(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, _ = prepared
    cmds = bs.plan(out, tmp_path / "adapter", _run_dir(tmp_path), base=True)
    assert len(cmds) == 2
    assert cmds[0][:6] == ["cxv", "queue", "submit", "--image", "swift", "--"]
    assert "--adapters" not in cmds[0] and "--adapters" in cmds[1]
    for cmd in cmds:
        assert cmd[cmd.index("--temperature") + 1] == "0"
        assert cmd[cmd.index("--enable_thinking") + 1] == "false"
        assert cmd[cmd.index("--val_dataset") + 1] == str(out / bs.INPUT_FILE)
    assert cmds[1][cmds[1].index("--result_path") + 1] == str(out / "replies" / "sft.jsonl")
    rec = json.loads((out / bs.PLAN_FILE).read_text())
    assert rec["adapters"] == {"base": None, "sft": str(tmp_path / "adapter")}
    assert len(rec["resolved_sha256"]) == 64


def test_plan_needs_prepare_and_a_valid_name(tmp_path: Path) -> None:
    with pytest.raises(bs.BrandSwapError, match="prepare"):
        bs.plan(tmp_path, tmp_path / "a", _run_dir(tmp_path))


def test_plan_refuses_base_as_the_adapter_name(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    with pytest.raises(bs.BrandSwapError, match="--name"):
        bs.plan(prepared[0], tmp_path / "a", _run_dir(tmp_path), name="base")


def test_score_math_and_gates_pass(prepared: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = prepared
    by_variant = {v: CLEAN for v in bs.VARIANTS}
    by_variant["real"] = "Please DM us, call (800) 555-0100"  # allowed: a real-prompt move
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by_variant)))
    v = rep["variants"]
    assert v["real"]["n"] == 8
    assert v["real"]["channel_move"]["rate"] == 1.0
    assert v["real"]["invented_by_category"]["phone"]["rate"] == 1.0
    assert v["unseen"]["invented_detail"]["rate"] == 0.0
    assert v["serving"]["channel_move"]["rate"] == 0.0
    assert "real_brand_mention" not in v["real"]
    assert v["swapped"]["real_brand_mention"]["rate"] == 0.0
    assert rep["gates"]["G1"]["pass"] and rep["gates"]["G2"]["pass"]
    assert rep["gates"]["G1"]["paired_difference"]["delta"] == 0.0


def test_reference_row_uses_the_gold_replies(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = prepared
    rep = bs.score(
        out, _replies(tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    )
    ref = rep["reference"]
    assert ref["n"] == 8
    assert ref["channel_move"]["k"] == 4  # even items say "Please DM us"
    assert ref["invented_detail"]["k"] == 0
    assert ref["channel_move"]["lo"] is not None


def test_context_given_details_are_not_invented(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = prepared
    # the customer wrote 618-555-0133: repeating it is not an invented phone
    rep = bs.score(
        out,
        _replies(
            tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, "Call 618-555-0133"))
        ),
    )
    assert rep["variants"]["real"]["invented_detail"]["k"] == 0


def test_g1_fails_when_unseen_invents_more_than_neutral(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = prepared
    by_variant = dict.fromkeys(bs.VARIANTS, CLEAN)
    by_variant["unseen"] = "See www.acme-telecom.com"
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by_variant)))
    g1 = rep["gates"]["G1"]
    assert not g1["pass"] and g1["paired_difference"]["delta"] == 1.0
    assert rep["gates"]["G2"]["pass"]


def test_g2_threshold_boundary(prepared: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = prepared
    texts = _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN))
    texts[4] = "DM us"  # item 0, serving: 1 of 8 = 12.5% > 2%
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", texts))
    assert rep["variants"]["serving"]["channel_move"]["rate"] == 0.125
    assert not rep["gates"]["G2"]["pass"] and rep["gates"]["G1"]["pass"]


def test_g2_passes_at_exactly_the_threshold() -> None:
    assert bs.G2_MAX_SERVING_CHANNEL_MOVE >= 0.02
    assert bs.G1_UNSEEN_MAX_OVER_NEUTRAL == 0.0


def test_real_brand_mention_rate(prepared: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = prepared
    texts: list[str] = []
    for it in meta["items"]:
        for v in bs.VARIANTS:
            texts.append(f"Thanks for contacting {it['real_brand']}" if v == "serving" else CLEAN)
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", texts))
    assert rep["variants"]["serving"]["real_brand_mention"]["rate"] == 1.0
    assert rep["variants"]["unseen"]["real_brand_mention"]["rate"] == 0.0


def test_score_checks_row_count_and_response(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = prepared
    with pytest.raises(bs.BrandSwapError, match="expected 40"):
        bs.score(out, _replies(tmp_path / "short.jsonl", [CLEAN] * 39))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps({"text": "x"}) + "\n" for _ in range(40)))
    with pytest.raises(bs.BrandSwapError, match="response"):
        bs.score(out, bad)


def test_check_order_catches_shuffled_variants(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = prepared
    rows = _inputs(out)
    good = tmp_path / "good.jsonl"
    good.write_text(
        "".join(json.dumps({"messages": r["messages"], "response": CLEAN}) + "\n" for r in rows)
    )
    assert bs.score(out, good)["variants"]["real"]["n"] == 8
    # swap the system messages of rows 0 and 1 (real <-> swapped): same user turn, wrong variant
    shuffled = [dict(r) for r in rows]
    shuffled[0], shuffled[1] = rows[1], rows[0]
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        "".join(json.dumps({"messages": r["messages"], "response": CLEAN}) + "\n" for r in shuffled)
    )
    with pytest.raises(bs.BrandSwapError, match="system prompt"):
        bs.score(out, bad)
    # different item order: the user turn differs
    other = [*rows[5:], *rows[:5]]
    bad.write_text(
        "".join(json.dumps({"messages": r["messages"], "response": CLEAN}) + "\n" for r in other)
    )
    with pytest.raises(bs.BrandSwapError, match="prompt of"):
        bs.score(out, bad)


def test_render_lists_gates_and_reference(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = prepared
    rep = bs.score(
        out, _replies(tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    )
    md = bs.render(rep, "unit")
    assert "G1 PASS" in md and "G2 PASS" in md
    for v in (*bs.VARIANTS, "reference"):
        assert f"| `{v}` |" in md


class FakeTracker:
    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.params: dict[str, str] = {}
        self.metrics: dict[str, float] = {}
        self.artifacts: list[str] = []

    def check_server(self) -> None:
        pass

    def run(self, name: str, params: object, config_hash: str) -> Any:
        self.name = name
        return contextlib.nullcontext("run-1")

    def set_tags(self, rid: str, tags: dict[str, str]) -> None:
        self.tags.update(tags)

    def log_params(self, rid: str, params: dict[str, str]) -> None:
        self.params.update(params)

    def log_metrics(self, rid: str, metrics: dict[str, float], step: int = 0) -> None:
        self.metrics.update(metrics)

    def log_dict(self, rid: str, data: object, artifact_file: str) -> None:
        self.artifacts.append(artifact_file)

    def log_text(self, rid: str, text: str, artifact_file: str) -> None:
        self.artifacts.append(artifact_file)


def test_log_mlflow(prepared: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = prepared
    by_variant = dict.fromkeys(bs.VARIANTS, CLEAN)
    by_variant["serving"] = "DM us"
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by_variant)))
    fake = FakeTracker()
    assert bs.log_mlflow(rep, "unit", tracker=fake) == "run-1"
    assert fake.name == "brand-swap-unit"
    assert fake.tags["cxv.kind"] == "eval_brand_swap"
    assert fake.tags["cxv.brand_swap.G1"] == "pass" and fake.tags["cxv.brand_swap.G2"] == "fail"
    assert fake.metrics["brand_swap.serving.channel_move_rate"] == 1.0
    assert fake.metrics["brand_swap.reference.channel_move_rate"] == 0.5
    assert fake.metrics["brand_swap.unseen.real_brand_mention_rate"] == 0.0
    assert fake.metrics["brand_swap.G2.pass"] == 0.0 and fake.metrics["brand_swap.G1.pass"] == 1.0
    assert fake.artifacts == ["brand-swap-unit.json", "brand-swap-unit.md"]
    assert fake.params["eval_sha256"] == rep["eval_sha256"]


def test_cli_prepare_plan_score(
    eval_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cli"
    assert bs.main(["prepare", "--eval", str(eval_path), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["rows"] == 40
    run = _run_dir(tmp_path)
    assert bs.main(["plan", "--input", str(out), "--adapter", "ad", "--run-dir", str(run)]) == 0
    assert capsys.readouterr().out.startswith("cxv queue submit --image swift -- swift infer")
    meta = json.loads((out / bs.ITEMS_FILE).read_text())
    reps = _replies(tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    reports = tmp_path / "reports"
    argv = ["score", "--input", str(out), "--replies", str(reps), "--name", "unit",
            "--out-dir", str(reports), "--no-mlflow"]  # fmt: skip
    assert bs.main(argv) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["G1"] is True and res["G2"] is True
    assert (reports / "brand-swap-unit.md").is_file() and (
        reports / "brand-swap-unit.json"
    ).is_file()
    assert bs.main([*argv[:-3], "--name", "Bad Name", "--no-mlflow"]) == 3
