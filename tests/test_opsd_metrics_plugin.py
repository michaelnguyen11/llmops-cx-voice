"""OPSD metrics plugin (task 3.5).

The settings loader and the callback's bookkeeping run everywhere (ms-swift is stubbed, torch is
not needed with the probe off). The torch helpers and the probe end to end (a tiny Llama built
from a config, CPU) skip without torch / transformers: run them with
``uv run --with torch --with transformers pytest tests/test_opsd_metrics_plugin.py``.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "plugins" / "cxv_opsd_metrics.py"


def _load(name: str = "cxv_opsd_metrics") -> Any:
    spec = importlib.util.spec_from_file_location(name, PLUGIN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


# --- ms-swift stubs ---------------------------------------------------------------------------


class _Base:
    def __init__(self, args: Any, trainer: Any) -> None:
        self.args = args
        self.trainer = trainer


@contextmanager
def _no_gc(model: Any, kwargs: Any = None) -> Iterator[None]:
    yield


@pytest.fixture
def swift_stub(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    cmap: dict[str, Any] = {}
    mods = {
        "swift": types.ModuleType("swift"),
        "swift.callbacks": types.ModuleType("swift.callbacks"),
        "swift.callbacks.base": types.ModuleType("swift.callbacks.base"),
        "swift.template": types.ModuleType("swift.template"),
        "swift.trainers": types.ModuleType("swift.trainers"),
    }
    mods["swift.callbacks"].callbacks_map = cmap  # type: ignore[attr-defined]
    mods["swift.callbacks.base"].TrainerCallback = _Base  # type: ignore[attr-defined]
    mods["swift.template"].TemplateInputs = SimpleNamespace(from_dict=lambda d: d)  # type: ignore[attr-defined]
    mods["swift.trainers"].disable_gradient_checkpointing = _no_gc  # type: ignore[attr-defined]
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return cmap


def _settings(tmp_path: Path, **kw: Any) -> Path:
    lines = [f"{k}: {str(v).lower() if isinstance(v, bool) else v}" for k, v in kw.items()]
    f = tmp_path / "opsd-metrics.yaml"
    f.write_text("\n".join(lines) + "\n")
    return f


class _Mean:
    def __init__(self) -> None:
        self.values: list[float] = []

    def update(self, v: float) -> None:
        self.values.append(v)


class _Tok:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text: str, add_special_tokens: bool = False) -> Any:
        return SimpleNamespace(input_ids=text.split())


def _trainer(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(
        custom_metrics={"train": defaultdict(_Mean)},
        _logs={"prompt": deque(), "completion": deque()},
        template=SimpleNamespace(tokenizer=_Tok()),
        **kw,
    )


def _args(tmp_path: Path, **kw: Any) -> SimpleNamespace:
    base = {
        "max_completion_length": 8,
        "log_completions": True,
        "output_dir": str(tmp_path / "out"),
        "resume_from_checkpoint": None,
        "gradient_checkpointing_kwargs": None,
    }
    return SimpleNamespace(**{**base, **kw})


def _flush(trainer: Any) -> dict[str, list[float]]:
    """What SwiftMixin.log would merge: every metric's values, then reset."""
    out = {k: m.values for k, m in trainer.custom_metrics["train"].items() if m.values}
    trainer.custom_metrics["train"].clear()
    return out


# --- settings -----------------------------------------------------------------------------------


def test_repo_settings_load() -> None:
    m = _load()
    s, sha = m.load_metrics_settings()
    assert s.kl_every == 50 and s.probe_n == 200 and s.kl_at_start is True
    assert s.probe_file is None and (REPO / s.slop_phrases).is_file()
    assert len(sha) == 64


@pytest.mark.parametrize(
    ("body", "msg"),
    [
        ("kl_evry: 5\n", "unknown keys"),
        ("kl_every: yes\n", "wrong type"),
        ("probe_n: '200'\n", "wrong type"),
        ("probe_file: 3\n", "wrong type"),
        ("gen_batch: 0\n", "required"),
        ("- a\n", "mapping"),
    ],
)
def test_bad_settings(tmp_path: Path, body: str, msg: str) -> None:
    f = tmp_path / "s.yaml"
    f.write_text(body)
    with pytest.raises(ValueError, match=msg):
        _load().load_metrics_settings(f)


# --- callback bookkeeping (no torch) ------------------------------------------------------------


def _callback(swift_stub: dict[str, Any], tmp_path: Path, **settings: Any) -> tuple[Any, Any]:
    m = _load("cxv_opsd_metrics_cb")
    m.SETTINGS_PATH = _settings(tmp_path, **settings)
    assert swift_stub["cxv_opsd_metrics"] is m.OpsdMetricsCallback
    trainer = _trainer()
    return m.OpsdMetricsCallback(_args(tmp_path), trainer), trainer


def test_completions_counted_once_across_logs(swift_stub: dict[str, Any], tmp_path: Path) -> None:
    cb, trainer = _callback(swift_stub, tmp_path, kl_every=0)
    completion = trainer._logs["completion"]
    added, counted = 0, 0
    for step in range(1, 13):
        if step % 2 == 1:  # a generation every other step, 3 completions each
            for j in range(3):
                completion.append(" ".join(["w"] * (step + j)))
                added += 1
        should_log = step == 1 or step % 5 == 0  # logging_first_step + logging_steps 5
        control = SimpleNamespace(should_log=should_log)
        cb.on_step_end(cb.args, SimpleNamespace(global_step=step), control)
        if step == 7:  # an extra log (e.g. eval) between interval logs
            cb.on_log(cb.args, None, control)
            completion.clear()  # step 7's items were already ingested above: none lost
        if should_log:
            logged = _flush(trainer)
            counted += int(sum(logged.get("cxv/completion_n", [0])))
            cb.on_log(cb.args, None, control)
            completion.clear()  # GKDTrainer.log after the callbacks
    assert counted + len(cb._pending) == added
    assert len(cb._pending) == 3  # step 11's completions wait for the next log


def test_flush_values_and_no_probe_when_off(swift_stub: dict[str, Any], tmp_path: Path) -> None:
    cb, trainer = _callback(swift_stub, tmp_path, kl_every=0)
    trainer._logs["completion"].extend(["- a list item", "Great question! ok", "w " * 8])
    cb.on_step_end(cb.args, SimpleNamespace(global_step=50), SimpleNamespace(should_log=True))
    logged = _flush(trainer)
    assert logged["cxv/completion_n"] == [3.0]
    assert logged["cxv/completion_markdown_share"] == [pytest.approx(1 / 3)]
    assert logged["cxv/completion_slop_share"] == [pytest.approx(1 / 3)]
    assert logged["cxv/completion_truncated_share"] == [pytest.approx(1 / 3)]
    assert not any(k.startswith("cxv/probe") for k in logged)


def test_resume_turns_probe_off(swift_stub: dict[str, Any], tmp_path: Path) -> None:
    m = _load("cxv_opsd_metrics_cb")
    m.SETTINGS_PATH = _settings(tmp_path, kl_every=50)
    cb = m.OpsdMetricsCallback(_args(tmp_path, resume_from_checkpoint="ckpt"), _trainer())
    assert cb.kl_every == 0


def test_no_swift_means_no_callback() -> None:
    m = _load()
    assert m.CALLBACK_NAME == "cxv_opsd_metrics"
    if "swift" not in sys.modules:
        assert m.OpsdMetricsCallback is None


# --- torch helpers ------------------------------------------------------------------------------


def test_token_kl_matches_definition_and_is_zero_for_equal() -> None:
    torch = pytest.importorskip("torch")
    m = _load()
    g = torch.Generator().manual_seed(0)
    p = torch.randn(3, 7, generator=g)
    q = torch.randn(3, 7, generator=g)
    ref = torch.nn.functional.kl_div(
        torch.log_softmax(q, -1), torch.log_softmax(p, -1), log_target=True, reduction="none"
    ).sum(-1)
    assert torch.allclose(m.token_kl(p, q), ref, atol=1e-6)
    assert torch.allclose(m.token_kl(p, p), torch.zeros(3), atol=1e-6)


def test_swapped_restores_exactly() -> None:
    torch = pytest.importorskip("torch")
    m = _load()
    lin = torch.nn.Linear(4, 3).to(torch.bfloat16)
    params = list(lin.parameters())
    ref = m.snapshot(params)
    with torch.no_grad():
        for p in params:
            p.add_(1.0)
    trained = m.snapshot(params)
    with m.swapped(params, ref):
        assert all(torch.equal(p, r) for p, r in zip(params, ref, strict=True))
    assert all(torch.equal(p, t) for p, t in zip(params, trained, strict=True))
    with pytest.raises(ValueError), m.swapped(params, ref[:1]):
        pass


def test_completion_length() -> None:
    m = _load()
    assert m.completion_length([5, 6, 2, 0, 0], {2}, 0) == 3
    assert m.completion_length([5, 6, 7, 0, 0], {2}, 0) == 3
    assert m.completion_length([5, 6, 7], {2}, None) == 3
    assert m.completion_length([2], {2}, 0) == 1


# --- the probe end to end (torch + transformers) ------------------------------------------------


def _tiny_trainer(torch: Any, transformers: Any) -> SimpleNamespace:
    cfg = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("lm_head"))  # the "LoRA": the only trainable weights
    rows = [
        {"messages": [{"role": "user", "content": f"q{i}"}], "teacher_prompt": f"t{i}"}
        for i in range(5)
    ]

    @contextmanager
    def ctx(template: Any, mode: str | None = None) -> Iterator[None]:
        assert mode == "transformers"
        yield

    def encode(inputs: Any) -> dict[str, list[int]]:
        text = inputs["messages"][-1]["content"]
        return {"input_ids": [2 + (ord(c) % 20) for c in text] + [3]}

    tok = _Tok()
    return SimpleNamespace(
        custom_metrics={"train": defaultdict(_Mean)},
        _logs={"prompt": deque(), "completion": deque()},
        template=SimpleNamespace(tokenizer=tok, encode=encode),
        model=model,
        accelerator=SimpleNamespace(unwrap_model=lambda m: m),
        train_dataset=SimpleNamespace(
            column_names=["messages", "teacher_prompt", "teacher_id"],
            select_columns=lambda cols: [{c: r[c] for c in cols} for r in rows],
        ),
        _template_context=ctx,
    )


def test_probe_kl_end_to_end(swift_stub: dict[str, Any], tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    m = _load("cxv_opsd_metrics_cb")
    m.SETTINGS_PATH = _settings(tmp_path, kl_every=2, probe_n=3, gen_batch=2, kl_at_start=True)
    trainer = _tiny_trainer(torch, transformers)
    model = trainer.model
    model.train()
    cb = m.OpsdMetricsCallback(_args(tmp_path), trainer)
    rng = torch.random.get_rng_state()
    cb.on_train_begin(cb.args, None, None)
    assert torch.equal(torch.random.get_rng_state(), rng)  # probe sampling left training RNG alone
    assert len(cb._prompts) == 3 and (tmp_path / "out" / "cxv_probe.json").is_file()
    start = cb._probe_kl()
    assert start and start["probe_kl"] == pytest.approx(0.0, abs=1e-6)
    assert model.training  # train mode restored

    with torch.no_grad():  # one "training step" on the trainable weights
        model.lm_head.weight.add_(torch.randn_like(model.lm_head.weight))
    trained = model.lm_head.weight.detach().clone()
    cb.on_step_end(cb.args, SimpleNamespace(global_step=1), SimpleNamespace(should_log=False))
    assert not _flush(trainer)  # not a probe step
    cb.on_step_end(cb.args, SimpleNamespace(global_step=2), SimpleNamespace(should_log=False))
    logged = _flush(trainer)
    assert logged["cxv/probe_kl"][0] > 0.01
    assert logged["cxv/probe_kl_seq"][0] >= logged["cxv/probe_kl"][0]
    assert logged["cxv/probe_len_mean"][0] >= 1
    assert torch.equal(model.lm_head.weight, trained)  # the reference swap was undone
