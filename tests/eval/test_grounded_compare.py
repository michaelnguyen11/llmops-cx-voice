"""Grounded comparison report: bootstrap, inputs, report, CLI exit codes [G.7]."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from grounded_helpers import item, write_eval, write_replies
from test_grounded_l2 import GOOD, FakeJudge
from typer.testing import CliRunner

from cx_voice.cli import app
from cx_voice.common.env import Settings
from cx_voice.common.schemas import EvalItem
from cx_voice.eval import cli_ops
from cx_voice.eval.grounded_compare import (
    PreconditionError,
    _l2_pairs,
    bootstrap_delta,
    compare,
    load_eval,
    load_replies,
    parse_replies_spec,
    render_markdown,
    template_for,
)
from cx_voice.eval.grounded_l2 import NOT_SAMPLED, L2Score

runner = CliRunner()


@pytest.fixture(autouse=True)
def _runs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The freeze index is read from ``$CXV_RUNS_DIR``: never the developer's real one."""
    monkeypatch.setenv("CXV_RUNS_DIR", str(tmp_path / "runs"))


def _items() -> list[EvalItem]:
    return [
        item("a1", public=[1]),
        item("a2", domain="ssa", reference="Renew online unless it expired [1]."),
        item("b1", "abstain", domain="abcd"),
        item("b2", "abstain", domain="va"),
        item("c1", "small_talk", domain="abcd"),
    ]


def _good(items: list[EvalItem]) -> dict[str, str]:
    return {i.id: i.reference for i in items}


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    items = _items()
    good = _good(items)
    plain = {**good, items[0].id: "Renew online.", items[3].id: "You can renew online."}
    bad = {**good, items[0].id: "See dmv.gov [9]."}
    return {
        "eval": write_eval(tmp_path / "eval.jsonl", items),
        "good": write_replies(tmp_path / "good.jsonl", good),
        "plain": write_replies(tmp_path / "plain.jsonl", plain),
        "bad": write_replies(tmp_path / "bad.jsonl", bad),
    }


# --- bootstrap -------------------------------------------------------------------------------


def test_bootstrap_is_deterministic_and_seeded() -> None:
    pairs = [(float(i % 2), float(i % 3 == 0)) for i in range(50)]
    a = bootstrap_delta(pairs, seed="0|m|x")
    assert a == bootstrap_delta(pairs, seed="0|m|x")
    assert a != bootstrap_delta(pairs, seed="1|m|x")
    assert a.lo is not None and a.hi is not None and a.delta is not None
    assert a.lo <= a.delta <= a.hi and a.n == 50


def test_bootstrap_edge_cases() -> None:
    same = bootstrap_delta([(1.0, 1.0)] * 10, seed="s")
    assert (same.delta, same.lo, same.hi) == (0.0, 0.0, 0.0)
    shift = bootstrap_delta([(0.0, 1.0)] * 10, seed="s")
    assert (shift.delta, shift.lo, shift.hi) == (1.0, 1.0, 1.0)
    empty = bootstrap_delta([], seed="s")
    assert empty.n == 0 and empty.delta is None and empty.lo is None


def test_bootstrap_interval_covers_a_known_difference() -> None:
    pairs = [(0.0, 1.0)] * 30 + [(0.0, 0.0)] * 70  # true delta 0.3
    d = bootstrap_delta(pairs, seed="x", resamples=2000)
    assert d.lo is not None and d.hi is not None
    assert 0.18 < d.lo < 0.3 < d.hi < 0.42


# --- inputs ----------------------------------------------------------------------------------


def test_replies_must_cover_every_item_once(tmp_path: Path) -> None:
    ids = [i.id for i in _items()]
    ok = {i: "x" for i in ids}
    assert load_replies(write_replies(tmp_path / "ok.jsonl", ok), ids) == ok
    missing = write_replies(tmp_path / "m.jsonl", {i: "x" for i in ids[1:]})
    with pytest.raises(PreconditionError, match="no reply"):
        load_replies(missing, ids)
    unknown = write_replies(tmp_path / "u.jsonl", {**ok, "abcd:zzz#1": "x"})
    with pytest.raises(PreconditionError, match="not a grounded eval item"):
        load_replies(unknown, ids)
    rows: list[dict[str, Any]] = [{"id": i, "reply": "x"} for i in ids] + [
        {"id": ids[0], "reply": "y"}
    ]
    with pytest.raises(PreconditionError, match="repeated"):
        load_replies(write_replies(tmp_path / "d.jsonl", rows), ids)
    extra = [{"id": i, "reply": "x", "score": 1} for i in ids]
    with pytest.raises(PreconditionError, match="not \\{id, reply\\}"):
        load_replies(write_replies(tmp_path / "e.jsonl", extra), ids)


@pytest.mark.parametrize("spec", ["plain", "=x.jsonl", "Plain=x", "a b=x", "plain="])
def test_bad_replies_spec(spec: str) -> None:
    with pytest.raises(PreconditionError):
        parse_replies_spec(spec)


# --- report ----------------------------------------------------------------------------------


def _md(rep: dict[str, Any]) -> str:
    meta = {
        "name": "t",
        "eval": {"path": "e", "sha256": "0" * 64},
        "replies": {m: {"path": m, "sha256": "0" * 64} for m in rep["models"]},
        "template": {**rep["template"], "source": "code"},
    }
    return render_markdown(rep, meta)


def test_compare_flags_hard_limits_and_deltas() -> None:
    items = _items()
    good = _good(items)
    bad = {**good, items[0].id: "See dmv.gov [9]."}
    rep = compare(items, {"good": good, "bad": bad})
    assert rep["failed_models"] == ["bad"]
    assert rep["hard_limits"] == {"raw_url": 0, "bad_link": 0, "empty_render": 0}
    assert rep["models"]["bad"]["l1"]["hard_by_expected"]["answer"] == {
        "raw_url": 1,
        "bad_link": 0,
    }
    d = rep["deltas"]["bad"]
    assert d["raw_url_rate"]["delta"] == pytest.approx(0.2)
    assert d["bad_link_rate"]["delta"] == 0.0
    assert not {"url_rate", "unprovenanced_url_rate", "citation_rate"} & set(d)
    assert d["abstention_accuracy"]["delta"] == 0.0
    assert rep["by_domain"] == {"abcd": 2, "dmv": 1, "ssa": 1, "va": 1}


def test_compare_link_rules_flow_into_report_and_markdown() -> None:
    items = _items()
    good = {**_good(items), items[0].id: "You can renew online {{link:1}}"}
    bad_link = {**good, items[0].id: "Renew {{link:7}}", items[2].id: "One moment {{link:1}}"}
    rep = compare(items, {"good": good, "bad": bad_link})
    assert rep["failed_models"] == ["bad"]
    g, b = rep["models"]["good"]["l1"], rep["models"]["bad"]["l1"]
    assert g["passed"] and g["rates"]["link_present_rate"]["n"] == 1  # only a1 is applicable
    assert g["rates"]["link_present_rate"]["rate"] == 1.0
    assert g["rates"]["link_absent_rate"]["n"] == 4
    assert b["hard_limits"]["bad_link"]["by_problem"] == {
        "link_not_linkable": 1,
        "unresolved_link": 1,
    }
    assert b["rates"]["link_present_rate"]["rate"] == 1.0  # present, but it fails bad_link
    assert b["rates"]["link_absent_rate"]["rate"] == 0.75
    assert rep["models"]["bad"]["l1"]["hard_by_expected"]["abstain"]["bad_link"] == 1
    assert rep["deltas"]["bad"]["link_absent_rate"]["delta"] == pytest.approx(-0.25)
    md = _md(rep)
    for text in ("`raw_url`", "`bad_link`", "link_present_rate", "link_absent_rate",
                 "link_no_url", "does not count against the model", "(1/1)", "too_many_links_rate",
                 "links_not_allowed_rate"):  # fmt: skip
        assert text in md
    assert "unprovenanced" not in md and "url_provenance" not in md


def test_compare_link_rates_are_not_applicable_without_applicable_items() -> None:
    items = [item("a1"), item("b1", "abstain")]  # no linkable chunk anywhere
    rep = compare(items, {"m": _good(items), "n": _good(items)})
    p = rep["models"]["m"]["l1"]["rates"]["link_present_rate"]
    assert (p["k"], p["n"], p["rate"]) == (0, 0, None)
    d = rep["deltas"]["n"]["link_present_rate"]
    assert d["n"] == 0 and d["delta"] is None and d["lo"] is None
    md = _md(rep)
    assert "n/a (0/0)" in md


def _cli(files: dict[str, Path], out: Path, *extra: str, provisional: bool = True) -> Any:
    """G.7 smoke runs use unregistered synthetic files, so they pass ``--allow-provisional``."""
    return runner.invoke(
        app,
        [
            "eval",
            "grounded",
            "--eval",
            str(files["eval"]),
            "--replies",
            f"plain={files['plain']}",
            "--name",
            "t",
            "--out-dir",
            str(out),
            *(["--allow-provisional"] if provisional else []),
            *extra,
        ],
    )


def test_cli_ok_writes_report(files: dict[str, Path], tmp_path: Path) -> None:
    res = _cli(files, tmp_path / "out", "--replies", f"good={files['good']}")
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["status"] == "ok" and payload["failed_models"] == []
    md = (tmp_path / "out" / "grounded-compare-t.md").read_text()
    assert "All models pass the hard limits." in md
    assert str(tmp_path) not in md  # file names only, no local paths
    assert str(tmp_path) not in (tmp_path / "out" / "grounded-compare-t.json").read_text()
    assert "### abstention_accuracy by domain" in md and "| abcd |" in md
    assert "## Deltas vs `plain`" in md
    data = json.loads((tmp_path / "out" / "grounded-compare-t.json").read_text())
    assert data["models"]["plain"]["l1"]["rates"]["abstention_accuracy"]["k"] == 1
    assert data["deltas"]["good"]["abstention_accuracy"]["delta"] == 0.5


def test_cli_hard_limit_exit_2(files: dict[str, Path], tmp_path: Path) -> None:
    res = _cli(files, tmp_path / "out", "--replies", f"bad={files['bad']}")
    assert res.exit_code == 2, res.output
    assert json.loads(res.output)["failed_models"] == ["bad"]
    md = (tmp_path / "out" / "grounded-compare-t.md").read_text()
    assert "**HARD LIMIT FAILED: `bad`**" in md


@pytest.mark.parametrize(
    "extra",
    [
        ["--replies", "plain=/nonexistent.jsonl"],  # repeated name
        ["--replies", "other=/nonexistent.jsonl"],  # unreadable
        ["--replies", "no-equals-sign"],
        ["--judge-limit", "5"],  # needs --judge
        ["--judge-model", "plain"],  # needs --judge
    ],
)
def test_cli_preconditions_exit_3(files: dict[str, Path], tmp_path: Path, extra: list[str]) -> None:
    res = _cli(files, tmp_path / "out", *extra)
    assert res.exit_code == 3, res.output
    assert json.loads(res.output)["status"] == "refused"


def test_cli_eval_without_grounded_items_exit_3(files: dict[str, Path], tmp_path: Path) -> None:
    files["eval"] = tmp_path / "empty.jsonl"
    files["eval"].write_text("")
    assert _cli(files, tmp_path / "out").exit_code == 3


def test_cli_judge_without_model_exit_3(
    files: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k, v in {
        "HF_TOKEN": "x",
        "HF_ORG": "x",
        "MLFLOW_TRACKING_URI": "http://127.0.0.1:1",
    }.items():
        monkeypatch.setenv(k, v)
    (tmp_path / "empty.env").write_text("")
    (tmp_path / "empty.env").chmod(0o600)
    monkeypatch.setenv("CXV_ENV_FILE", str(tmp_path / "empty.env"))
    monkeypatch.delenv("CXV_JUDGE_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    res = _cli(files, tmp_path / "out", "--judge")
    assert res.exit_code == 3, res.output
    assert "CXV_JUDGE_MODEL" in json.loads(res.output)["error"]


def _settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": "placeholder",
            "hf_org": "acme",
            "mlflow_tracking_uri": "http://127.0.0.1:1",
            "cxv_runs_dir": tmp_path / "runs",
            "cxv_judge_model": "claude-opus-5-5",
        }
    )


def test_judge_path_with_fake_scorer(files: dict[str, Path], tmp_path: Path) -> None:
    opts = cli_ops.GroundedOptions(
        files["eval"],
        [f"plain={files['plain']}", f"good={files['good']}"],
        judge=True,
        judge_limit=3,
        name="j",
        out_dir=tmp_path / "out",
        judge_models=("good",),
        allow_provisional=True,
    )
    judge = FakeJudge(lambda it: GOOD)
    code, payload = cli_ops.run_grounded(
        opts, lambda _: None, settings=_settings(tmp_path), scorer=judge
    )
    assert code == 0, payload
    assert len(judge.seen) == 3
    data = json.loads((tmp_path / "out" / "grounded-compare-j.json").read_text())
    assert "l2" not in data["models"]["plain"]
    l2 = data["models"]["good"]["l2"]
    assert l2["sampled"] == 3 and l2["judged"] == 3 and l2["failed"] == 0
    assert l2["correctness_mean"] == 5.0
    assert "faithful" not in data["deltas"]["good"]  # baseline not judged: no L2 delta
    md = (tmp_path / "out" / "grounded-compare-j.md").read_text()
    assert "Not judged: `plain`" in md and "rubric sha256" in md


def test_judge_model_must_name_a_replies_file(files: dict[str, Path], tmp_path: Path) -> None:
    opts = cli_ops.GroundedOptions(
        files["eval"],
        [f"plain={files['plain']}"],
        judge=True,
        out_dir=tmp_path / "out",
        judge_models=("nope",),
        allow_provisional=True,
    )
    code, payload = cli_ops.run_grounded(
        opts, lambda _: None, settings=_settings(tmp_path), scorer=FakeJudge(lambda it: GOOD)
    )
    assert code == 3 and payload["status"] == "refused"


def test_bootstrap_ends_use_the_same_rounding() -> None:
    """Symmetric data gives a symmetric interval (same nearest-rank rule at both ends)."""
    pairs = [(0.0, 1.0), (1.0, 0.0)] * 25
    d = bootstrap_delta(pairs, seed="sym", resamples=2001)
    assert d.delta == 0.0 and d.lo is not None and d.hi is not None
    assert d.lo < 0 < d.hi


def test_l2_pairs_count_a_failure_against_its_model() -> None:
    ok = L2Score("x", "answer", True, 0, 5, 5)
    bad = L2Score("x", "answer", reason="bad_verdict")
    skip = L2Score("x", "answer", reason=NOT_SAMPLED)
    assert _l2_pairs([ok, ok, skip], [bad, ok, skip], "faithful") == [(1.0, 0.0), (1.0, 1.0)]
    assert _l2_pairs([ok], [bad], "correctness") == [(5.0, 1.0)]


def test_md2d_answer_item_without_domain_refuses(tmp_path: Path) -> None:
    it = item("a")
    assert it.retrieval is not None
    no_hint = it.model_copy(
        update={"retrieval": it.retrieval.model_copy(update={"query": "How do I renew?"})}
    )
    path = write_eval(tmp_path / "e.jsonl", [no_hint])
    with pytest.raises(PreconditionError, match="have no domain"):
        load_eval(path)
    small = write_eval(tmp_path / "s.jsonl", [item("s", "small_talk")])  # allowed: unknown
    assert len(load_eval(small)) == 1


def test_template_from_manifest_or_code(tmp_path: Path) -> None:
    from cx_voice.common.rag_prompt import template_info

    ev = tmp_path / "grounded" / "eval" / "eval-grounded-v1.jsonl"
    ev.parent.mkdir(parents=True)
    ev.write_text("")
    assert template_for(ev)["source"].startswith("code")
    manifest = tmp_path / "grounded" / "manifest.json"
    manifest.write_text(json.dumps({"template": template_info()}))
    t = template_for(ev)
    assert t["source"] == "grounded/manifest.json" and t["matches_code"] is True
    manifest.write_text(json.dumps({"template": {**template_info(), "sha256": "0" * 64}}))
    assert template_for(ev)["matches_code"] is False


# --- freeze status (G.11) --------------------------------------------------------------------


def _register(tmp_path: Path, eval_file: Path, *, scored: bool, version: int = 1) -> Any:
    """Put ``eval_file`` in the index under its name's E as the current entry."""
    from cx_voice.data import eval_freeze as fz

    data = eval_file.read_bytes()
    idx = fz.FreezeIndex(tmp_path / "runs")
    with idx.transaction() as tx:
        plan = tx.decide(
            template_id="tmpl-1", template_sha256="t" * 64, eval_version=version, data=data,
            content_digest=fz.sha256_hex(data)[::-1], rows=5, scored=scored,
            freeze_unscored_eval=True, replace_provisional_eval=False,
            provenance=fz.Provenance("/b", "cfg", "run9", "g" * 40, False),
        )  # fmt: skip
        tx.commit(plan)
    return idx


def _named(files: dict[str, Path], tmp_path: Path, name: str = "eval-grounded-v1.jsonl") -> Path:
    named = tmp_path / name
    named.write_bytes(files["eval"].read_bytes())
    return named


def test_unregistered_eval_is_refused_without_the_flag(
    files: dict[str, Path], tmp_path: Path
) -> None:
    res = _cli(files, tmp_path / "out", provisional=False)
    assert res.exit_code == 3, res.output
    err = json.loads(res.output)["error"]
    assert "unregistered" in err and "--allow-provisional" in err
    assert not (tmp_path / "out").exists()  # nothing was read further or written


def test_unregistered_eval_with_the_flag_is_marked_in_json_and_markdown(
    files: dict[str, Path], tmp_path: Path
) -> None:
    res = _cli(files, tmp_path / "out")
    assert res.exit_code == 0, res.output
    data = json.loads((tmp_path / "out" / "grounded-compare-t.json").read_text())
    ef = data["eval_freeze"]
    assert ef["status"] == "unregistered" and ef["sha256"] == data["meta"]["eval"]["sha256"]
    assert ef["tag"] is None and ef["provisional"] is None
    md = (tmp_path / "out" / "grounded-compare-t.md").read_text()
    assert md.splitlines()[2] == "> **PROVISIONAL EVAL (unregistered): not the eval of record**"


def test_final_eval_runs_without_the_flag_and_has_no_banner(
    files: dict[str, Path], tmp_path: Path
) -> None:
    named = _named(files, tmp_path)
    _register(tmp_path, named, scored=True)
    files["eval"] = named
    res = _cli(files, tmp_path / "out", provisional=False)
    assert res.exit_code == 0, res.output
    data = json.loads((tmp_path / "out" / "grounded-compare-t.json").read_text())
    assert data["eval_freeze"] == {
        "status": "final", "tag": "eval-grounded-v1", "template_id": "tmpl-1",
        "eval_version": 1, "sha256": data["meta"]["eval"]["sha256"], "scored": True,
        "provisional": False, "mlflow_run_id": "run9",
    }  # fmt: skip
    assert "PROVISIONAL" not in (tmp_path / "out" / "grounded-compare-t.md").read_text()


def test_provisional_eval_needs_the_flag_and_gets_the_banner(
    files: dict[str, Path], tmp_path: Path
) -> None:
    named = _named(files, tmp_path)
    _register(tmp_path, named, scored=False)
    files["eval"] = named
    res = _cli(files, tmp_path / "out", provisional=False)
    assert res.exit_code == 3 and "provisional" in json.loads(res.output)["error"]
    res = _cli(files, tmp_path / "out")
    assert res.exit_code == 0, res.output
    data = json.loads((tmp_path / "out" / "grounded-compare-t.json").read_text())
    assert data["eval_freeze"]["status"] == "provisional" and data["eval_freeze"]["scored"] is False
    md = (tmp_path / "out" / "grounded-compare-t.md").read_text()
    assert "PROVISIONAL EVAL (provisional): not the eval of record" in md


def test_status_is_per_key_and_per_file_name(files: dict[str, Path], tmp_path: Path) -> None:
    """Identical bytes registered under another E, or a file named otherwise, do not count."""
    registered = _named(files, tmp_path, "eval-grounded-v1.jsonl")
    _register(tmp_path, registered, scored=True)
    files["eval"] = _named(files, tmp_path, "eval-grounded-v2.jsonl")
    res = _cli(files, tmp_path / "out", provisional=False)
    assert res.exit_code == 3 and "unregistered" in json.loads(res.output)["error"]
    files["eval"] = _named(files, tmp_path, "renamed.jsonl")  # same bytes, not the key's name
    res = _cli(files, tmp_path / "out", provisional=False)
    assert res.exit_code == 3 and "unregistered" in json.loads(res.output)["error"]


def test_superseded_eval_is_not_final(files: dict[str, Path], tmp_path: Path) -> None:
    from cx_voice.data import eval_freeze as fz

    named = _named(files, tmp_path)
    idx = _register(tmp_path, named, scored=False)
    with idx.transaction() as tx:
        plan = tx.decide(
            template_id="tmpl-1", template_sha256="t" * 64, eval_version=1,
            data=b'{"id": "other"}\n', content_digest="d" * 64, rows=1, scored=True,
            freeze_unscored_eval=False, replace_provisional_eval=True,
            provenance=fz.Provenance("/b", "cfg", "run10", "g" * 40, False),
        )  # fmt: skip
        tx.commit(plan)
    files["eval"] = named
    res = _cli(files, tmp_path / "out", provisional=False)
    assert res.exit_code == 3 and "superseded" in json.loads(res.output)["error"]


def test_unreadable_index_always_refuses_even_with_the_flag(
    files: dict[str, Path], tmp_path: Path
) -> None:
    named = _named(files, tmp_path)
    idx = _register(tmp_path, named, scored=True)
    idx.key_path("tmpl-1", 1).write_text("{")
    files["eval"] = named
    res = _cli(files, tmp_path / "out")  # --allow-provisional given
    assert res.exit_code == 3 and "freeze key file" in json.loads(res.output)["error"]
    assert not (tmp_path / "out").exists()
