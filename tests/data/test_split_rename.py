"""The dev -> test split rename and its compatibility shim (task 1.6, owner decision 2026-12-11).

``train | test | eval``: ``test`` is the old ``dev``; ``eval`` (files, Hub tags, flags) is
unchanged. The legacy name ``dev`` stays in exactly four hash / name inputs so that existing
builds, stage caches, the paused v1 attempt group and label pilots do not move.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from cx_voice.common.config import DataConfig, SFTMixConfig, SplitConfig, load_data_config
from cx_voice.common.env import Settings
from cx_voice.data import cli_ops
from cx_voice.data import label as lb
from cx_voice.data.attempts import group_id
from cx_voice.data.cli_ops import score_run_name
from cx_voice.data.format import (
    LEGACY_SPLIT_NAMES,
    SPLITS,
    data_config_hash,
    legacy_split,
)

ROOT = Path(__file__).resolve().parents[2]
ENV = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-judge"}

# data_config_hash of the repository configs, computed on main BEFORE the rename (env above).
# The pilot hash moved on purpose in G.11 (#91: score.judge.batch_size 1 -> 5, was bbc2ed99a71a).
PHASE_MINUS_1_HASH = "853cdbf3d6ad"
GROUNDED_PILOT_HASH = "8c7a8ab94bb8"

# sha256 of repr([(conv, turn, split initial), ...]) of ordered_pool(targets(), 42), computed
# with the pre-rename code (the middle split was called "dev", shown as "d").
OLD_ORDER_SHA = "208ce650406fe5994dd65368302e9cc98df4b1d6f0433b570f35f735e135d535"


# --- naming ---


def test_split_names_and_legacy_mapping() -> None:
    assert SPLITS == ("train", "test", "eval")
    assert lb.LABEL_SPLITS == ("train", "test", "eval")
    assert LEGACY_SPLIT_NAMES == {"test": "dev"}
    assert [legacy_split(s) for s in SPLITS] == ["train", "dev", "eval"]


# --- old config keys are refused ---


def test_old_split_key_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"data\.split\.dev was renamed to data\.split\.test"):
        SplitConfig.model_validate({"dev": 0.1, "eval": 0.1})
    assert SplitConfig.model_validate({"test": 0.1, "eval": 0.1}).test == 0.1


def _raw(name: str) -> dict[str, Any]:
    text = (ROOT / f"configs/data/{name}.yaml").read_text(encoding="utf-8")
    return dict(
        yaml.safe_load(
            text.replace("${HF_ORG}", "acme").replace("${CXV_JUDGE_MODEL}", "claude-judge")
        )
    )


def test_old_keys_in_a_data_yaml_are_refused(tmp_path: Path) -> None:
    raw = _raw("grounded-pilot")["data"]
    raw["split"] = {"dev": 0.05, "eval": 0.05, "seed": 42}
    p = tmp_path / "old-split.yaml"
    p.write_text(yaml.safe_dump({"data": raw}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"data\.split\.dev was renamed to data\.split\.test"):
        load_data_config(p, env=ENV)

    raw = _raw("grounded-pilot")["data"]
    raw["grounded"]["resplit"] = {"from": "train", "dev": 0.05, "eval": 0.05, "seed": 42}
    p = tmp_path / "old-resplit.yaml"
    p.write_text(yaml.safe_dump({"data": raw}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"resplit\.dev was renamed to .*resplit\.test.*eval is"):
        load_data_config(p, env=ENV)


def test_dev_label_splits_value_is_refused_with_the_rename() -> None:
    for splits in (("dev",), ("train", "dev", "eval")):
        opts = cli_ops.BuildOptions(Path("x.yaml"), no_publish=True, label_splits=splits)
        msg = cli_ops._check_options(opts) or ""
        assert "renamed to `test`" in msg and "train,test,eval" in msg
    ok = cli_ops.BuildOptions(Path("x.yaml"), no_publish=True, label_splits=("train", "test"))
    assert cli_ops._check_options(ok) is None


# --- shim point 1: data_config_hash ---


def test_repo_config_hashes_are_unchanged_by_the_rename() -> None:
    for name, want in (
        ("phase-minus-1", PHASE_MINUS_1_HASH),
        ("grounded-pilot", GROUNDED_PILOT_HASH),
    ):
        cfg = load_data_config(ROOT / f"configs/data/{name}.yaml", env=ENV)
        # task 3.2 set mix.sft.base in grounded-pilot (a new build on purpose); without it the
        # hash is still the pre-rename one
        base = cfg.model_copy(update={"mix": cfg.mix.model_copy(update={"sft": SFTMixConfig()})})
        assert data_config_hash(base) == want, name


def test_grounded_pilot_hash_with_the_sft_tool_share() -> None:
    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    assert cfg.mix.sft.base == 0.10
    assert data_config_hash(cfg) == "eb4825a58c9f" != GROUNDED_PILOT_HASH


def test_hash_dumps_the_legacy_keys() -> None:
    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    dump = cfg.model_dump(mode="json")
    dump["split"] = {("dev" if k == "test" else k): v for k, v in dump["split"].items()}
    rs = dump["grounded"]["resplit"]
    dump["grounded"]["resplit"] = {("dev" if k == "test" else k): v for k, v in rs.items()}
    blob = json.dumps(dump, sort_keys=True, allow_nan=False)
    assert data_config_hash(cfg) == hashlib.sha256(blob.encode()).hexdigest()[:12]
    # the value still matters: a different test share is a different build
    other = cfg.model_copy(update={"split": cfg.split.model_copy(update={"test": 0.1})})
    assert data_config_hash(other) != data_config_hash(cfg)


def test_hash_without_grounded_block() -> None:
    cfg: DataConfig = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=ENV)
    assert cfg.grounded is None and data_config_hash(cfg) == PHASE_MINUS_1_HASH


# --- shim point 2: the -ls<splits> directory suffix ---


def test_local_dir_suffix_keeps_the_legacy_names() -> None:
    s = Settings.model_construct(cxv_cache_dir=Path("/c"))
    cfg = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=ENV)
    opts = cli_ops.BuildOptions(
        Path("x.yaml"), no_score=True, no_publish=True, label_limit=5,
        label_splits=("train", "test", "eval"),
    )  # fmt: skip
    assert cli_ops.local_dir(s, opts, "4bf059a15474", cfg) == Path(
        "/c/data/4bf059a15474-e1-unscored-label5-lstrain+dev+eval"
    )
    plain = cli_ops.BuildOptions(Path("x.yaml"), no_score=True)
    assert cli_ops.local_dir(s, plain, "h", cfg).name == "h-e1-unscored"


# --- shim point 3: the attempt-group flags ---


def test_attempt_group_carries_the_legacy_label_splits(tmp_path: Path) -> None:
    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    s = Settings.model_construct(cxv_runs_dir=tmp_path)
    opts = cli_ops.BuildOptions(
        Path("x.yaml"), label_all=True, label_splits=("train", "test", "eval"), eval_version=2
    )
    ledger = cli_ops.attempt_ledger(s, cfg, "cfghash", opts)
    assert ledger is not None
    # the flags exactly as the pre-rename code built them
    old_flags = (None, None, None, True, False, ("train", "dev", "eval"), 2)
    assert ledger.base == group_id("cfghash", score_run_name(cfg), old_flags)


# --- shim point 4: label.ordered_pool ---


def _targets(middle: str) -> list[lb.LabelTarget]:
    out: list[lb.LabelTarget] = []
    for i, split in enumerate(("train", middle, "eval")):
        for c in range(12):
            for t in (1, 3):
                for d in ("billing", "tech"):
                    for a in ("respond_solution", "other"):
                        out.append(lb.LabelTarget(c + 100 * i, t, d, a, split))
    return out


def test_ordered_pool_draws_the_same_turns_as_before_the_rename() -> None:
    order = lb.ordered_pool(_targets("test"), 42)
    initial = {"train": "t", "test": "d", "eval": "e"}  # "d": the old "dev"
    key = repr([(t.conv, t.turn, initial[t.split]) for t in order])
    assert hashlib.sha256(key.encode()).hexdigest() == OLD_ORDER_SHA
