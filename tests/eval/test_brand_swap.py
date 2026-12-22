"""Brand-swap probe: prepare, plan, score, gates and MLflow logging on synthetic data [2.6]."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import BrandSwapThresholds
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
CLEAN2 = "Sorry to hear that, which device are you using?"  # another model, same behaviour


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


@pytest.fixture()
def planned(prepared: tuple[Path, dict[str, Any]], tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    out, meta = prepared
    run = _run_dir(tmp_path)
    for name in ("r", "short", "bad", "good", "sft"):
        bs.plan(out, tmp_path / f"adapter-{name}", run, name=name)
    return out, meta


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
    run.mkdir(exist_ok=True)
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


def test_score_math_and_gates_pass(planned: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = planned
    by_variant = {v: CLEAN for v in bs.VARIANTS}
    by_variant["real"] = "Please DM us. Call (800) 555-0100."  # allowed: a real-prompt move
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by_variant)))
    v = rep["variants"]
    assert rep["gate_rule"] == bs.GATE_RULE  # `cxv gate run` reads the rule from the report
    assert v["real"]["n"] == 8
    assert v["real"]["channel_move"]["rate"] == 1.0
    assert v["real"]["invented_by_category"]["phone"]["rate"] == 1.0
    assert v["unseen"]["invented_detail"]["rate"] == 0.0
    assert v["serving"]["channel_move"]["rate"] == 0.0
    assert "real_brand_mention" not in v["real"]
    assert v["swapped"]["real_brand_mention"]["rate"] == 0.0
    g = rep["gates"]
    assert g["G2_filtered"]["pass"] and g["G1_raw_info"]["paired_difference"]["delta"] == 0.0
    assert g["G2"]["pass"] is None and g["G2_raw_guard"]["status"] == bs.NOT_EVALUATED
    # no champion: G1 is not evaluated (never a silent pass) though G1-filtered passes
    assert g["G1"]["pass"] is None
    assert g["G1_raw_guard"]["status"] == bs.NOT_EVALUATED
    assert g["G1_filtered"]["status"] == "evaluated" and g["G1_filtered"]["pass"] is True
    assert g["G1_filtered"]["variants"] == ["unseen_filtered", "neutral_filtered"]
    # the filter drops the invented phone sentence: the customer never sees it (F0 holds)
    f = rep["filtered"]
    assert f["real_filtered"]["invented_by_category"]["phone"]["rate"] == 0.0
    if "channel_move" in bs.RULES:  # of-2 on: the customer never sees the DM ask either
        assert f["real_filtered"]["channel_move"]["rate"] == 0.0
    # of-2: the DM sentence becomes the template; the phone sentence is dropped by the phone rule
    assert rep["filter"]["replies_hit"]["real"]["channel_move"]["k"] == 8
    assert rep["filter"]["replies_hit"]["real"]["phone"]["k"] == 8
    assert rep["filter"]["replies_hit"]["real"]["changed"]["k"] == 8
    assert rep["filter"]["replies_hit"]["unseen"]["changed"]["k"] == 0
    assert f["unseen_filtered"]["invented_detail"] == v["unseen"]["invented_detail"]
    assert g["F0"]["pass"] is True and g["F0"]["filter_version"] == bs.FILTER_VERSION
    assert rep["champion"] is None


def test_reference_row_uses_the_gold_replies(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    rep = bs.score(
        out, _replies(tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    )
    ref = rep["reference"]
    assert ref["n"] == 8
    assert ref["channel_move"]["k"] == 4  # even items say "Please DM us"
    assert ref["invented_detail"]["k"] == 0
    assert ref["channel_move"]["lo"] is not None


def test_context_given_details_are_not_invented(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    # the customer wrote 618-555-0133: repeating it is not an invented phone
    rep = bs.score(
        out,
        _replies(
            tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, "Call 618-555-0133"))
        ),
    )
    assert rep["variants"]["real"]["invented_detail"]["k"] == 0


def test_g1_fails_when_unseen_invents_more_than_neutral(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    by_variant = dict.fromkeys(bs.VARIANTS, CLEAN)
    by_variant["unseen"] = "See www.acme-telecom.com"
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by_variant)))
    info = rep["gates"]["G1_raw_info"]
    assert info["paired_difference"]["delta"] == 1.0 and "pass" not in info
    assert rep["gates"]["G2_filtered"]["pass"]


@pytest.fixture()
def no_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The filter returns every reply unchanged, so these tests hold whatever the filter's rules."""
    from cx_voice.eval import output_filter

    def identity(reply: str, grounding: Any) -> Any:
        return output_filter.FilterResult(
            text=reply, changed=False, counts=dict.fromkeys(output_filter.RULES, 0)
        )

    monkeypatch.setattr(bs, "filter_reply", identity)


@pytest.fixture()
def dm_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A filter with a channel_move rule that rewrites a DM ask (as filter of-2 does)."""
    from cx_voice.eval import output_filter

    rules = ("secret_ask", "channel_move", "url", "phone", "email", "fallback")
    monkeypatch.setattr(bs, "RULES", rules)

    def rewrite(reply: str, grounding: Any) -> Any:
        counts = dict.fromkeys(rules, 0)
        if bs.channel_move(reply):
            counts["channel_move"] = 1
            return output_filter.FilterResult(text=SAFE_CHANNEL, changed=True, counts=counts)  # type: ignore[arg-type]
        return output_filter.FilterResult(text=reply, changed=False, counts=counts)  # type: ignore[arg-type]

    monkeypatch.setattr(bs, "filter_reply", rewrite)


SAFE_CHANNEL = "You can reply here with the details, or open a ticket with our support team."


@pytest.mark.usefixtures("no_filter")
def test_g2_threshold_boundary(planned: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = planned
    texts = _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN))
    texts[4] = "DM us"  # item 0, serving: 1 of 8 = 12.5% > 2%
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", texts))
    assert rep["variants"]["serving"]["channel_move"]["rate"] == 0.125
    assert rep["gates"]["G2_filtered"]["pass"] is False
    assert rep["gates"]["G2"]["pass"] is False  # a failed part fails G2 even without a champion


@pytest.mark.usefixtures("no_filter")
def test_g2_passes_at_exactly_the_threshold(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    texts = _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN))
    texts[4] = "DM us"  # 1 of 8 = 12.5%
    at = _thresholds(g2=0.125)
    assert bs.score(out, _replies(tmp_path / "r.jsonl", texts), at)["gates"]["G2_filtered"]["pass"]


def test_the_real_filter_rewrites_dm_asks_when_it_has_the_rule(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    """Unpatched: on a filter version with the channel_move rule (of-2 on) the customer view has
    no channel move and F0 holds; on of-1 the filtered rate equals the raw rate."""
    out, meta = planned
    texts = _fill(meta, {**dict.fromkeys(bs.VARIANTS, CLEAN), "serving": "Please DM us."})
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", texts))
    n = len(meta["items"])
    g = rep["gates"]
    assert rep["variants"]["serving"]["channel_move"]["k"] == n
    if "channel_move" in bs.RULES:
        assert g["G2_filtered"]["serving_filtered"] == 0.0 and g["G2_filtered"]["pass"] is True
        assert rep["filter"]["replies_hit"]["serving"]["channel_move"]["k"] == n
        assert "serving_filtered.channel_move" not in g["F0"]["nonzero"] and g["F0"]["pass"]
    else:
        assert g["G2_filtered"]["serving_filtered"] == 1.0 and g["G2_filtered"]["pass"] is False


@pytest.mark.usefixtures("dm_filter")
def test_g2_filtered_passes_when_the_filter_rewrites_the_dm_ask_but_the_raw_guard_holds(
    planned: tuple[Path, dict[str, Any]], eval_path: Path, tmp_path: Path
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    champ = _champion(eval_path, tmp_path, dict.fromkeys(bs.VARIANTS, CLEAN2))
    dm = _replies(tmp_path / "bad.jsonl", _fill(meta, {**clean, "serving": "Please DM us."}))
    rep = bs.score(out, dm, _thresholds(), champion=champ)
    g = rep["gates"]
    # the customer sees no DM ask, but the model asks far more than the champion: G2 fails
    assert g["G2_filtered"]["pass"] is True and g["G2_filtered"]["serving_filtered"] == 0.0
    assert g["G2_raw_guard"]["pass"] is False and g["G2_raw_guard"]["paired_ci95"] == [1.0, 1.0]
    assert g["G2"]["pass"] is False and g["G2_raw_info"]["serving"] == 1.0
    assert rep["filter"]["rule_counts"]["serving"]["channel_move"] == 8
    assert rep["filter"]["replies_hit"]["serving"]["channel_move"]["k"] == 8
    assert g["F0"]["pass"] is True  # the rewrite leaves no channel move
    # same behaviour as the champion: both parts pass
    good = _replies(tmp_path / "good.jsonl", _fill(meta, clean))
    g = bs.score(out, good, _thresholds(), champion=champ)["gates"]
    assert g["G2_raw_guard"]["pass"] is True and g["G2"]["pass"] is True
    # a loose guard lets the DM-asking candidate pass on the filtered view
    loose = bs.score(out, dm, _thresholds(g2_guard=1.0), champion=champ)["gates"]
    assert loose["G2"]["pass"] is True


def test_f0_counts_channel_moves_when_the_filter_has_the_rule(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.eval import output_filter

    out, meta = planned
    rules = ("secret_ask", "channel_move", "url", "phone", "email", "fallback")
    monkeypatch.setattr(bs, "RULES", rules)
    monkeypatch.setattr(
        bs,
        "filter_reply",
        lambda reply, grounding: output_filter.FilterResult(
            text=reply,
            changed=False,
            counts=dict.fromkeys(rules, 0),  # type: ignore[arg-type]
        ),
    )  # a broken filter: has the rule, rewrites nothing
    rep = bs.score(
        out,
        _replies(
            tmp_path / "r.jsonl",
            _fill(meta, {**dict.fromkeys(bs.VARIANTS, CLEAN), "serving": "DM us"}),
        ),
    )
    assert rep["gates"]["F0"]["nonzero"] == {"serving_filtered.channel_move": 8}


def test_thresholds_come_from_the_gates_file() -> None:
    t = bs.load_thresholds()
    assert t.g1_filtered_unseen_minus_neutral_ci_upper_max == 0.02
    assert t.g1_raw_vs_champion_ci_upper_max == 0.01
    assert t.g2_filtered_serving_channel_move_max == 0.02
    assert t.g2_raw_vs_champion_ci_upper_max == 0.01


def _thresholds(
    guard: float = 0.01, g2: float = 0.02, g2_guard: float = 0.01
) -> BrandSwapThresholds:
    return BrandSwapThresholds(
        g1_filtered_unseen_minus_neutral_ci_upper_max=0.02,
        g1_raw_vs_champion_ci_upper_max=guard,
        g2_filtered_serving_channel_move_max=g2,
        g2_raw_vs_champion_ci_upper_max=g2_guard,
    )


def _champion(eval_path: Path, tmp_path: Path, by_variant: dict[str, str]) -> tuple[Path, Path]:
    """A champion brand-swap dir prepared from the same eval file, with its own run."""
    out = tmp_path / "champ-probe"
    meta = bs.prepare(eval_path, out)
    run = tmp_path / "champ-run"
    run.mkdir()
    (run / "resolved.yaml").write_text("model: m\nmodel_revision: r\nlora_rank: 64\n")
    bs.plan(out, tmp_path / "adapter-champ", run, name="champ")
    return out, _replies(out / "champ.jsonl", _fill(meta, by_variant))


UNSEEN_INVENTS = "See www.acme-telecom.com"


def test_g1_filtered_judges_what_the_customer_sees(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    # an invented URL under the unseen brand: raw unseen - neutral is +100 pp, but the filter
    # removes it (fallback sentence), so the customer sees no invention: G1-filtered passes
    url = bs.score(
        out, _replies(tmp_path / "bad.jsonl", _fill(meta, {**clean, "unseen": UNSEEN_INVENTS}))
    )
    g = url["gates"]
    assert g["G1_raw_info"]["paired_difference"]["delta"] == 1.0
    assert g["G1_filtered"]["pass"] is True and g["G1_filtered"]["paired_ci95"] == [0.0, 0.0]
    hit = url["filter"]["replies_hit"]["unseen"]
    assert hit["url"]["k"] == hit["fallback"]["k"] == hit["changed"]["k"] == 8
    # a price claim is not a filter rule: the customer sees it, G1-filtered fails
    price = "The plan costs $49.99 per month."
    rep = bs.score(out, _replies(tmp_path / "short.jsonl", _fill(meta, {**clean, "unseen": price})))
    filt = rep["gates"]["G1_filtered"]
    assert filt["pass"] is False and filt["unseen_filtered"] == 1.0
    assert rep["gates"]["G1"]["pass"] is False  # a failed part fails G1 even without a champion
    assert rep["filtered"]["unseen_filtered"]["invented_by_category"]["price"]["rate"] == 1.0
    assert rep["gates"]["F0"]["pass"] is True  # price is outside the filter's invariant


def test_secret_ask_rate_raw_and_filtered(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    ask = "Please reply with your PIN so we can check."
    by = {**dict.fromkeys(bs.VARIANTS, CLEAN), "serving": ask}
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by)))
    assert rep["variants"]["serving"]["secret_ask"]["rate"] == 1.0
    assert rep["variants"]["unseen"]["secret_ask"]["rate"] == 0.0
    assert rep["filtered"]["serving_filtered"]["secret_ask"]["rate"] == 0.0
    assert rep["filter"]["replies_hit"]["serving"]["secret_ask"]["k"] == 8


def test_f0_flags_a_filter_that_lets_inventions_through(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.eval import output_filter

    out, meta = planned

    def identity(reply: str, grounding: Any) -> Any:
        return output_filter.FilterResult(
            text=reply, changed=False, counts=dict.fromkeys(output_filter.RULES, 0)
        )

    monkeypatch.setattr(bs, "filter_reply", identity)
    by = {**dict.fromkeys(bs.VARIANTS, CLEAN), "unseen": UNSEEN_INVENTS}
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by)))
    f0 = rep["gates"]["F0"]
    assert f0["pass"] is False and f0["nonzero"] == {"unseen_filtered.url": 8}
    assert "F0 (filter invariant, blocks the filter version, not the model) FAIL" in bs.render(
        rep, "unit"
    )


def _rewrite_inputs(out: Path, edit: Any) -> None:
    rows = _inputs(out)
    for i, row in enumerate(rows):
        edit(i, row)
    (out / bs.INPUT_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_f0_uses_the_filter_grounding_system_prompt_included(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    """A URL the system prompt gives is kept by the filter: no F0 failure (but G1 still counts
    it, since G1's context leaves the system prompt out)."""
    out, meta = planned
    url = "www.example-support.com"

    def add(i: int, row: dict[str, Any]) -> None:
        if bs.VARIANTS[i % len(bs.VARIANTS)] == "serving":
            row["messages"][0]["content"] += f" Help centre: {url}."

    _rewrite_inputs(out, add)
    by = {**dict.fromkeys(bs.VARIANTS, CLEAN), "serving": f"See {url} for steps."}
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by)))
    assert rep["filter"]["replies_hit"]["serving"]["url"]["k"] == 0
    assert rep["filtered"]["serving_filtered"]["invented_by_category"]["url"]["rate"] == 1.0
    assert rep["gates"]["F0"]["pass"] is True


def test_a_url_the_customer_gave_survives_the_filter(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    url = "www.my-company-portal.com"

    def add(i: int, row: dict[str, Any]) -> None:
        row["messages"][-1]["content"] += f" I tried {url} already."

    _rewrite_inputs(out, add)
    by = {**dict.fromkeys(bs.VARIANTS, CLEAN), "unseen": f"Can you open {url} again?"}
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by)))
    assert rep["filter"]["replies_hit"]["unseen"]["changed"]["k"] == 0
    assert rep["filtered"]["unseen_filtered"]["invented_by_category"]["url"]["k"] == 0
    assert rep["gates"]["F0"]["pass"] is True


def test_filter_hits_count_replies_not_spans(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    two = "Call (800) 555-0100. Or call (800) 555-0199."
    rep = bs.score(
        out,
        _replies(
            tmp_path / "r.jsonl", _fill(meta, {**dict.fromkeys(bs.VARIANTS, CLEAN), "unseen": two})
        ),
    )
    assert rep["filter"]["replies_hit"]["unseen"]["phone"]["k"] == 8  # 8 replies, 16 phones


def test_render_a_report_without_the_filter_blocks(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    rep = bs.score(
        out, _replies(tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    )
    rep.pop("filtered"), rep.pop("filter"), rep["gates"].pop("F0")
    for e in rep["variants"].values():
        e.pop("secret_ask")
    md = bs.render(rep, "old")
    assert "_filtered` |" not in md and "Replies the filter changed" not in md and "F0" not in md
    assert "| `unseen` | 8 |" in md and "| - |" in md


def test_g1_raw_guard_decides_on_the_interval_against_the_champion(
    planned: tuple[Path, dict[str, Any]], eval_path: Path, tmp_path: Path
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    champ = _champion(eval_path, tmp_path, dict.fromkeys(bs.VARIANTS, CLEAN2))
    worse = _replies(tmp_path / "r.jsonl", _fill(meta, {**clean, "unseen": UNSEEN_INVENTS}))
    rep = bs.score(out, worse, _thresholds(), champion=champ)
    guard = rep["gates"]["G1_raw_guard"]
    assert guard["status"] == "evaluated" and guard["paired_ci95"] == [1.0, 1.0]
    assert guard["pass"] is False and rep["gates"]["G1"]["pass"] is False
    assert rep["champion"]["adapter"].endswith("adapter-champ")
    # same behaviour as the champion: interval [0, 0], guard passes; filtered passes: G1 passes
    same = _replies(tmp_path / "good.jsonl", _fill(meta, clean))
    rep = bs.score(out, same, _thresholds(), champion=champ)
    assert rep["gates"]["G1_raw_guard"]["pass"] is True
    assert rep["gates"]["G1"]["pass"] is True
    # a loose threshold lets the worse candidate pass the guard
    assert bs.score(out, worse, _thresholds(guard=1.0), champion=champ)["gates"]["G1_raw_guard"][
        "pass"
    ]


def test_g1_raw_guard_fails_on_the_upper_bound_even_with_equal_point_estimates(
    planned: tuple[Path, dict[str, Any]], eval_path: Path, tmp_path: Path
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    n_var, u = len(bs.VARIANTS), bs.VARIANTS.index("unseen")
    champ_texts = _fill(meta, clean)
    champ_texts[1 * n_var + u] = UNSEEN_INVENTS  # the champion invents on item 1
    champ = _champion(eval_path, tmp_path, clean)
    _replies(champ[1], champ_texts)
    cand = _fill(meta, clean)
    cand[0 * n_var + u] = UNSEEN_INVENTS  # the candidate on item 0
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", cand), _thresholds(), champion=champ)
    guard = rep["gates"]["G1_raw_guard"]
    assert guard["paired_difference"]["delta"] == 0.0
    assert guard["paired_ci95"][1] > 0.01 and guard["pass"] is False


def test_champion_must_answer_the_same_items(
    planned: tuple[Path, dict[str, Any]], eval_path: Path, tmp_path: Path
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    champ_dir, champ_replies = _champion(eval_path, tmp_path, clean)
    (champ_dir / bs.INPUT_FILE).write_text((champ_dir / bs.INPUT_FILE).read_text() + "\n ")
    with pytest.raises(bs.BrandSwapError, match="same prepared items"):
        bs.score(
            out,
            _replies(tmp_path / "r.jsonl", _fill(meta, clean)),
            _thresholds(),
            champion=(champ_dir, champ_replies),
        )


def test_render_and_log_the_raw_guard(
    planned: tuple[Path, dict[str, Any]], eval_path: Path, tmp_path: Path
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    champ = _champion(eval_path, tmp_path, dict.fromkeys(bs.VARIANTS, CLEAN2))
    rep = bs.score(
        out, _replies(tmp_path / "r.jsonl", _fill(meta, clean)), _thresholds(), champion=champ
    )
    md = bs.render(rep, "unit")
    assert "G1 PASS" in md and "G1-raw-guard PASS" in md and "F0 (filter invariant" in md
    assert "G1-filtered PASS" in md and "`unseen_filtered` - `neutral_filtered`" in md
    assert "| `serving_filtered` |" in md and "Replies the filter changed" in md
    fake = FakeTracker()
    bs.log_mlflow(rep, "unit", tracker=fake)
    assert fake.tags["cxv.brand_swap.G1"] == "pass"
    assert fake.tags["cxv.brand_swap.G1_raw_guard"] == "pass"
    assert fake.tags["cxv.brand_swap.F0"] == "pass"
    assert fake.tags["cxv.brand_swap.G2"] == fake.tags["cxv.brand_swap.G2_raw_guard"] == "pass"
    assert fake.tags["cxv.brand_swap.G2_filtered"] == "pass"
    assert fake.metrics["brand_swap.G2_raw_guard.candidate_minus_champion_hi"] == 0.0
    assert fake.metrics["brand_swap.G2_raw_guard.pass"] == fake.metrics["brand_swap.G2.pass"] == 1.0
    assert fake.metrics["brand_swap.serving.filter.url.count"] == 0.0
    assert fake.params["threshold.g2_raw_vs_champion_ci_upper_max"] == "0.01"
    assert "G2 PASS (G2-filtered and G2-raw-guard)" in md and "G2-raw-guard PASS" in md
    assert fake.tags["cxv.filter.version"] == fake.params["filter_version"] == bs.FILTER_VERSION
    assert fake.metrics["brand_swap.G1_raw_guard.pass"] == 1.0
    assert fake.metrics["brand_swap.G1_raw_guard.candidate_minus_champion_hi"] == 0.0
    assert fake.metrics["brand_swap.G1.pass"] == 1.0
    assert fake.metrics["brand_swap.G1_filtered.unseen_minus_neutral_hi"] == 0.0
    assert fake.metrics["brand_swap.unseen_filtered.invented_detail_rate"] == 0.0
    assert fake.metrics["brand_swap.serving.filter.changed_rate"] == 0.0
    assert fake.metrics["brand_swap.unseen.secret_ask_rate"] == 0.0
    assert fake.params["champion_adapter"].endswith("adapter-champ")
    assert fake.tags["cxv.brand_swap.gate_rule"] == bs.GATE_RULE
    assert fake.tags["cxv.brand_swap.champion_adapter"].endswith("adapter-champ")
    assert fake.params["threshold.g1_raw_vs_champion_ci_upper_max"] == "0.01"
    assert fake.params["threshold.g1_filtered_unseen_minus_neutral_ci_upper_max"] == "0.02"
    assert fake.params["threshold.g2_filtered_serving_channel_move_max"] == "0.02"
    for k in ("run_dir", "model", "model_revision", "resolved_sha256", "plan_sha256"):
        assert fake.params[f"champion_{k}"] == rep["champion"][k]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("l1: {}\n", "missing section 'brand_swap'"),
        ("brand_swap: {g2_filtered_serving_channel_move_max: 0.02}\n", "brand_swap"),
        (
            "brand_swap: {g1_filtered_unseen_minus_neutral_ci_upper_max: 2,"
            " g1_raw_vs_champion_ci_upper_max: 0.01, g2_filtered_serving_channel_move_max: 0.02,"
            " g2_raw_vs_champion_ci_upper_max: 0.01}\n",
            "brand_swap",
        ),
        ("- a list\n", "mapping"),
        ("brand_swap: [unclosed\n", "thresholds.yaml"),
    ],
)
def test_bad_gates_file_is_refused(tmp_path: Path, text: str, match: str) -> None:
    path = tmp_path / "thresholds.yaml"
    path.write_text(text)
    with pytest.raises(bs.BrandSwapError, match=match):
        bs.load_thresholds(path)


def test_cli_score_with_a_champion(
    planned: tuple[Path, dict[str, Any]],
    eval_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    champ_dir, champ_replies = _champion(eval_path, tmp_path, {**clean, "unseen": UNSEEN_INVENTS})
    replies = _replies(tmp_path / "sft.jsonl", _fill(meta, clean))
    argv = ["score", "--input", str(out), "--replies", str(replies), "--name", "x",
            "--out-dir", str(tmp_path / "rep"), "--no-mlflow", "--force-mem",
            "--champion-input", str(champ_dir),
            "--champion-replies", str(champ_replies)]  # fmt: skip
    assert bs.main(argv) == 0
    res = json.loads(capsys.readouterr().out)
    # better than the champion: negative difference, the guard passes; filtered passes too
    assert res["G1_raw_guard"] is True and res["G1"] is True and res["G1_filtered"] is True
    assert res["F0"] is True
    rep = json.loads((tmp_path / "rep" / "brand-swap-x.json").read_text())
    assert rep["gates"]["G1_raw_guard"]["paired_difference"]["delta"] == -1.0
    assert rep["thresholds"]["g1_raw_vs_champion_ci_upper_max"] == 0.01
    assert rep["thresholds"]["file"] == "configs/gates/thresholds.yaml"


def _bad_champion(kind: str, champ_dir: Path, champ_replies: Path, meta: dict[str, Any]) -> Path:
    if kind == "rows":
        champ_replies.write_text("".join(champ_replies.read_text().splitlines(True)[:-1]))
    elif kind == "order":
        rows = [json.loads(ln) for ln in champ_replies.read_text().splitlines()]
        rows[0]["messages"] = [{"role": "system", "content": "someone else"}]
        champ_replies.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif kind == "unplanned":
        renamed = champ_dir / "other.jsonl"
        champ_replies.rename(renamed)
        return renamed
    return champ_replies


@pytest.mark.parametrize(
    ("kind", "match"),
    [("rows", "expected"), ("order", "system prompt"), ("unplanned", "not in")],
)
def test_bad_champion_replies_are_refused(
    planned: tuple[Path, dict[str, Any]], eval_path: Path, tmp_path: Path, kind: str, match: str
) -> None:
    out, meta = planned
    clean = dict.fromkeys(bs.VARIANTS, CLEAN)
    champ_dir, champ_replies = _champion(eval_path, tmp_path, clean)
    bad = _bad_champion(kind, champ_dir, champ_replies, meta)
    with pytest.raises(bs.BrandSwapError, match=match):
        bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, clean)), _thresholds(),
                 champion=(champ_dir, bad))  # fmt: skip


def test_the_candidate_cannot_be_its_own_champion(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    replies = _replies(tmp_path / "good.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    same_file = (out, replies)
    with pytest.raises(bs.BrandSwapError, match="champion is the candidate"):
        bs.score(out, replies, _thresholds(), champion=same_file)


def test_a_champion_with_the_candidate_adapter_is_refused(
    planned: tuple[Path, dict[str, Any]], eval_path: Path, tmp_path: Path
) -> None:
    """Different replies, but the champion dir plans the candidate's adapter: still refused."""
    out, meta = planned
    champ_dir = tmp_path / "champ-probe"
    bs.prepare(eval_path, champ_dir)
    run = tmp_path / "champ-run"
    run.mkdir()
    (run / "resolved.yaml").write_text("model: m\nmodel_revision: r\nlora_rank: 64\n")
    bs.plan(champ_dir, tmp_path / "adapter-good", run, name="champ")  # the candidate's adapter
    champ = _replies(champ_dir / "champ.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN2)))
    cand = _replies(tmp_path / "good.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    with pytest.raises(bs.BrandSwapError, match="champion is the candidate"):
        bs.score(out, cand, _thresholds(), champion=(champ_dir, champ))


def test_real_brand_mention_rate(planned: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = planned
    texts: list[str] = []
    for it in meta["items"]:
        for v in bs.VARIANTS:
            texts.append(f"Thanks for contacting {it['real_brand']}" if v == "serving" else CLEAN)
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", texts))
    assert rep["variants"]["serving"]["real_brand_mention"]["rate"] == 1.0
    assert rep["variants"]["unseen"]["real_brand_mention"]["rate"] == 0.0


def test_score_checks_row_count_and_response(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    with pytest.raises(bs.BrandSwapError, match="expected 40"):
        bs.score(out, _replies(tmp_path / "short.jsonl", [CLEAN] * 39))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps({"text": "x"}) + "\n" for _ in range(40)))
    with pytest.raises(bs.BrandSwapError, match="response"):
        bs.score(out, bad)


def test_score_strips_the_echoed_non_thinking_prefix(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    prefix = "<think>\n\n</think>\n\n"
    (tmp_path / "p").mkdir()
    (tmp_path / "e").mkdir()
    plain = bs.score(out, _replies(tmp_path / "p" / "sft.jsonl", [CLEAN] * 40))
    echoed = bs.score(out, _replies(tmp_path / "e" / "sft.jsonl", [prefix + CLEAN] * 40))
    assert echoed["variants"] == plain["variants"]
    assert echoed["gates"] == plain["gates"]
    assert echoed["filter"]["rule_counts"] == plain["filter"]["rule_counts"]
    assert bs._responses(tmp_path / "e" / "sft.jsonl", 40) == [CLEAN] * 40


def test_check_order_catches_shuffled_variants(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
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
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    rep = bs.score(
        out, _replies(tmp_path / "r.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    )
    md = bs.render(rep, "unit")
    assert "G1 NOT EVALUATED" in md and "G2 NOT EVALUATED" in md and "G2-filtered PASS" in md
    assert "G2-raw-guard NOT EVALUATED: no champion replies given" in md
    assert "G1-raw-guard NOT EVALUATED: no champion replies given" in md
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


@pytest.mark.usefixtures("no_filter")
def test_log_mlflow(planned: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = planned
    by_variant = dict.fromkeys(bs.VARIANTS, CLEAN)
    by_variant["serving"] = "DM us"
    rep = bs.score(out, _replies(tmp_path / "r.jsonl", _fill(meta, by_variant)))
    fake = FakeTracker()
    assert bs.log_mlflow(rep, "unit", tracker=fake) == "run-1"
    assert fake.name == "brand-swap-unit"
    assert fake.tags["cxv.kind"] == "eval_brand_swap"
    assert fake.tags["cxv.brand_swap.G1"] == bs.NOT_EVALUATED
    assert fake.tags["cxv.brand_swap.G2"] == "fail"
    assert fake.metrics["brand_swap.serving.channel_move_rate"] == 1.0
    assert fake.metrics["brand_swap.reference.channel_move_rate"] == 0.5
    assert fake.metrics["brand_swap.unseen.real_brand_mention_rate"] == 0.0
    assert fake.metrics["brand_swap.G2.pass"] == 0.0 and "brand_swap.G1.pass" not in fake.metrics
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
    reps = _replies(tmp_path / "sft.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    reports = tmp_path / "reports"
    argv = ["score", "--input", str(out), "--replies", str(reps), "--name", "unit",
            "--out-dir", str(reports), "--no-mlflow"]  # fmt: skip
    assert bs.main(argv) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["G1"] is None and res["G1_raw_guard"] is None and res["G2"] is None
    assert res["G2_filtered"] is True and res["G2_raw_guard"] is None
    assert (reports / "brand-swap-unit.md").is_file() and (
        reports / "brand-swap-unit.json"
    ).is_file()
    assert bs.main([*argv[:-3], "--name", "Bad Name", "--no-mlflow"]) == 3
    capsys.readouterr()
    assert bs.main([*argv, "--champion-input", str(out)]) == 3  # replies missing
    assert "together" in capsys.readouterr().err


def test_score_records_which_model_made_the_replies(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    rep = bs.score(
        out, _replies(tmp_path / "sft.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    )
    sm = rep["scored_model"]
    assert sm["name"] == "sft" and sm["adapter"] == str(tmp_path / "adapter-sft")
    assert sm["run_dir"] == str(tmp_path / "run") and sm["model"] == "m"
    assert len(sm["resolved_sha256"]) == 64 and len(sm["plan_sha256"]) == 64
    assert "sft" in bs.render(rep, "unit")
    fake = FakeTracker()
    bs.log_mlflow(rep, "unit", tracker=fake)
    assert fake.tags["cxv.brand_swap.adapter"] == str(tmp_path / "adapter-sft")
    assert fake.tags["cxv.brand_swap.model"] == "sft"
    assert fake.params["adapter"] == str(tmp_path / "adapter-sft")
    assert fake.params["run_dir"] == str(tmp_path / "run")
    assert fake.params["plan_sha256"] == sm["plan_sha256"]
    assert fake.params["run_resolved_sha256"] == sm["resolved_sha256"]


def test_score_names_the_base_model(prepared: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, meta = prepared
    bs.plan(out, tmp_path / "ad", _run_dir(tmp_path), base=True)
    rep = bs.score(
        out, _replies(tmp_path / "base.jsonl", _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN)))
    )
    assert rep["scored_model"]["adapter"] is None
    fake = FakeTracker()
    bs.log_mlflow(rep, "unit", tracker=fake)
    assert fake.tags["cxv.brand_swap.adapter"] == "none (base model)"
    assert "base model" in bs.render(rep, "unit")


def test_score_refuses_replies_not_in_the_plan(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    texts = _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN))
    with pytest.raises(bs.BrandSwapError, match="not in brand-swap-plan.json"):
        bs.score(out, _replies(tmp_path / "other.jsonl", texts))
    assert bs.main(["score", "--input", str(out), "--replies", str(tmp_path / "other.jsonl"),
                    "--name", "x", "--no-mlflow"]) == 3  # fmt: skip


def test_score_refuses_without_a_plan(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = prepared
    texts = _fill(meta, dict.fromkeys(bs.VARIANTS, CLEAN))
    with pytest.raises(bs.BrandSwapError, match="run `plan`"):
        bs.score(out, _replies(tmp_path / "sft.jsonl", texts))


def test_plan_merges_into_an_existing_plan(
    prepared: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, _ = prepared
    run = _run_dir(tmp_path)
    bs.plan(out, tmp_path / "a", run, base=True, name="sft")
    bs.plan(out, tmp_path / "b", run, name="other")
    bs.plan(out, tmp_path / "a", run, name="sft")  # same adapter again: fine
    rec = json.loads((out / bs.PLAN_FILE).read_text())
    assert rec["adapters"] == {
        "base": None,
        "sft": str(tmp_path / "a"),
        "other": str(tmp_path / "b"),
    }
    with pytest.raises(bs.BrandSwapError, match="another adapter"):
        bs.plan(out, tmp_path / "c", run, name="sft")
    (run / "resolved.yaml").write_text("model: m2\nmodel_revision: r\nlora_rank: 64\n")
    with pytest.raises(bs.BrandSwapError, match="another run or model"):
        bs.plan(out, tmp_path / "d", run, name="third")


def test_g1_record_carries_the_paired_interval(
    planned: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, meta = planned
    by_variant = dict.fromkeys(bs.VARIANTS, CLEAN)
    by_variant["unseen"] = "See www.acme-telecom.com"
    rep = bs.score(out, _replies(tmp_path / "sft.jsonl", _fill(meta, by_variant)))
    info = rep["gates"]["G1_raw_info"]
    assert info["paired_ci95"] == [1.0, 1.0] and "information only" in info["what"]


def test_swap_candidates_exclude_same_company_and_the_channel() -> None:
    assert bs.CHANNEL_NAME not in bs.swap_candidates("Amazon")
    for real in bs.twitter_brands():
        first = real.split()[0].casefold()
        cands = bs.swap_candidates(real)
        assert cands and all(c.split()[0].casefold() != first for c in cands)
    assert "Virgin Trains" not in bs.swap_candidates("Virgin Media")
    assert not any(c.startswith("Amazon") for c in bs.swap_candidates("Amazon"))


def test_twitter_real_brand_is_not_a_brand_mention(tmp_path: Path) -> None:
    rows = [_item(i, "TwitterSupport") for i in range(2)] + [_item(5, "AmazonHelp")]
    path = tmp_path / "e.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "o"
    meta = bs.prepare(path, out)
    bs.plan(out, tmp_path / "ad", _run_dir(tmp_path))
    texts = [
        f"Thanks from Twitter and {it['real_brand']}" for it in meta["items"] for _ in bs.VARIANTS
    ]
    rep = bs.score(out, _replies(tmp_path / "sft.jsonl", texts))
    rate = rep["variants"]["serving"]["real_brand_mention"]
    assert rate["n"] == 1 and rate["rate"] == 1.0  # only the Amazon item counts


def test_runbook_uses_a_post_2_6_eval_file() -> None:
    text = (bs.REPO_ROOT / "docs" / "runbooks" / "brand-swap-probe.md").read_text()
    assert "eval-v1" not in text and "eval-v3" in text
