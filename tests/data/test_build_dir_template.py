"""The grounded build directory carries the prompt-template token (task G.5)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from cx_voice.common import rag_prompt
from cx_voice.common.config import load_data_config
from cx_voice.common.env import Settings
from cx_voice.data import cli_ops
from cx_voice.data.format import data_config_hash

ROOT = Path(__file__).resolve().parents[2]
ENV = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-judge"}
S = Settings.model_construct(cxv_cache_dir=Path("/c"))
PHASE_MINUS_1_HASH = "853cdbf3d6ad"  # as in tests/data/test_split_rename.py


def _golden(name: str) -> str:
    spec = importlib.util.spec_from_file_location("_tc", ROOT / "tests/common/test_config.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return str(getattr(mod, name))


def _opts(**kw: object) -> cli_ops.BuildOptions:
    return cli_ops.BuildOptions(Path("x.yaml"), no_score=True, no_publish=True, **kw)  # type: ignore[arg-type]


def test_plain_name_is_unchanged_for_phase_minus_1() -> None:
    cfg = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=ENV)
    h = data_config_hash(cfg)
    assert h == PHASE_MINUS_1_HASH
    assert cli_ops.local_dir(S, _opts(), h, cfg).name == "853cdbf3d6ad-e1-unscored"
    assert cli_ops.local_dir(S, _opts(limit=5), h, cfg).name == "853cdbf3d6ad-e1-unscored-limit5"


def test_grounded_name_gets_a_short_safe_template_token() -> None:
    tok = rag_prompt.template_token()
    assert re.fullmatch(r"[0-9a-f]{8}", tok)
    opts = _opts(label_limit=5, label_splits=("train", "test", "eval"))
    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    name = cli_ops.local_dir(S, opts, "4bf059a15474", cfg).name
    assert name == f"4bf059a15474-e1-unscored-label5-lstrain+dev+eval-t{tok}"


def test_a_new_template_gets_a_new_dir_but_no_hash_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)

    def snapshot() -> tuple[str, ...]:
        return (
            data_config_hash(cfg),
            cli_ops.score_run_name(cfg),
            cli_ops.label_run_name(cfg.score),
            cli_ops.local_dir(S, _opts(), "h", cfg).name,
        )

    before = snapshot()
    monkeypatch.setattr(rag_prompt, "TEMPLATE_ID", "provisional-last-user-v3")
    after = snapshot()
    assert before[:3] == after[:3]  # data hash, score store, label store
    assert before[3] != after[3]


def test_golden_hashes_do_not_read_the_template(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag_prompt, "TEMPLATE_ID", "other")
    cfg = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=ENV)
    assert data_config_hash(cfg) == PHASE_MINUS_1_HASH
    assert _golden("GOLDEN_HASH") == "8d355ece5593"  # run_config_hash golden, test_config.py


def test_out_dir_skips_the_token() -> None:
    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    opts = _opts(out_dir=Path("/o/mine"))
    assert cli_ops.local_dir(S, opts, "h", cfg) == Path("/o/mine")


def test_build_passes_the_cfg_to_local_dir() -> None:
    """Call-site check: the build path hands ``cfg`` itself to ``local_dir`` (nothing to forget)."""
    import inspect

    src = inspect.getsource(cli_ops._execute)
    assert re.search(r"local_dir\(\s*settings,\s*opts,\s*cfg_hash,\s*cfg,?\s*\)", src)
    sig = inspect.signature(cli_ops.local_dir)
    assert sig.parameters["cfg"].default is inspect.Parameter.empty


def test_template_change_at_the_same_e_lands_in_a_new_dir_but_the_index_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: a new template gets a new dir (G.5), so only the freeze index (G.11) can refuse it."""
    from test_freeze_variants import EVAL_FILE, ctx, make_result, write

    from cx_voice.data.format import FrozenEvalError

    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    s = Settings.model_construct(cxv_cache_dir=tmp_path / "cache")
    opts = _opts()
    dir_a = cli_ops.local_dir(s, opts, "h", cfg)
    write(make_result(), dir_a, ctx(tmp_path, freeze_unscored=True))  # tmp runs dir, fake log
    assert (dir_a / EVAL_FILE).exists()

    monkeypatch.setattr(rag_prompt, "TEMPLATE_ID", "provisional-last-user-v3")
    dir_b = cli_ops.local_dir(s, opts, "h", cfg)
    assert dir_b != dir_a  # the dir-level guard no longer sees dir A's eval file
    with pytest.raises(FrozenEvalError, match="bump the eval version"):
        write(make_result(), dir_b, ctx(tmp_path, freeze_unscored=True, run="run2"))
    assert not (dir_b / EVAL_FILE).exists()
