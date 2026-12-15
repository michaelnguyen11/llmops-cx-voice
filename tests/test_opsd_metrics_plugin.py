"""OPSD metrics plugin (task 3.5).

The settings loader and the callback's bookkeeping run everywhere (ms-swift is stubbed, torch is
not needed with the probe off). The torch helpers and the probe end to end (a tiny Llama built
from a config, CPU) skip without torch / transformers: run them with
``uv run --with torch --with transformers pytest tests/test_opsd_metrics_plugin.py``. The smoke
gate runs this whole file inside the swift image, where nothing may skip
(``tests/test_smoke_opsd.py::test_plugin_tests_in_image``): keep it free of host-only imports
(it runs there with ``--noconftest`` and without ``src`` on the path).
"""

from __future__ import annotations

import importlib.util
import json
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


SETTINGS_ENV = "CXV_OPSD_METRICS_SETTINGS"  # the plugin's override (checked below)


@pytest.fixture
def swift_stub(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    # Every callback test goes through here. The tests that set m.SETTINGS_PATH rely on the
    # override being unset (a developer shell or the smoke container may have it).
    monkeypatch.delenv(SETTINGS_ENV, raising=False)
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
    assert s.kl_every == 100 and s.probe_n == 200 and s.kl_at_start is True
    assert s.probe_file is None and (REPO / s.slop_phrases).is_file()
    assert len(sha) == 64
    assert s.len_flag_ratio == 0.6 and s.len_flag_logs == 2


@pytest.mark.parametrize(
    ("body", "msg"),
    [
        ("kl_evry: 5\n", "unknown keys"),
        ("kl_every: yes\n", "wrong type"),
        ("probe_n: '200'\n", "wrong type"),
        ("probe_file: 3\n", "wrong type"),
        ("gen_batch: 0\n", "required"),
        ("len_flag_ratio: 1.5\n", "required"),
        ("len_flag_ratio: -0.1\n", "required"),
        ("len_flag_logs: 0\n", "required"),
        ("len_flag_ratio: 'x'\n", "wrong type"),
        ("len_flag_logs: 2.5\n", "wrong type"),
        ("len_flag_ratio: true\n", "wrong type"),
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


def test_settings_env_override(
    swift_stub: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``CXV_OPSD_METRICS_SETTINGS`` (the smoke's probe settings) wins over ``SETTINGS_PATH``;
    unset or empty, the repo file is read. The queue never passes it
    (``tests/ops/test_launcher.py::test_opsd_settings_override_never_reaches_a_job``)."""
    m = _load("cxv_opsd_metrics_cb")
    assert m.SETTINGS_ENV == SETTINGS_ENV
    assert m.settings_path({}) == m.SETTINGS_PATH
    assert m.settings_path({SETTINGS_ENV: ""}) == m.SETTINGS_PATH
    smoke = _settings(tmp_path, kl_every=7, probe_n=2)
    assert m.settings_path({SETTINGS_ENV: str(smoke)}) == smoke
    m.SETTINGS_PATH = tmp_path / "missing.yaml"  # must not be read
    monkeypatch.setenv(SETTINGS_ENV, str(smoke))
    cb = m.OpsdMetricsCallback(_args(tmp_path), _trainer())
    assert cb.kl_every == 7 and cb.settings.probe_n == 2
    assert cb.settings_sha == m.load_metrics_settings(smoke)[1]


def test_forward_inputs_drop_labels_and_packed_keys(
    swift_stub: dict[str, Any], tmp_path: Path
) -> None:
    """A one-sequence collate adds packed-sequence keys (qwen.py:559-561) that the trainer's
    batches never carry; the probe forward gets neither them nor ``labels``."""
    cb, trainer = _callback(swift_stub, tmp_path, kl_every=0)

    @contextmanager
    def ctx(template: Any, mode: str | None = None) -> Iterator[None]:
        yield

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        ids = batch[0]["input_ids"]
        packed = {"cu_seq_lens_q": [0, 3], "cu_seq_lens_k": [0, 3], "max_length_q": 3,
                  "max_length_k": 3}  # fmt: skip
        return {"input_ids": ids, "labels": ids, "position_ids": [0, 1, 2], **packed}

    trainer.template.data_collator = collate
    trainer._template_context = ctx
    got = cb._forward_inputs([5, 6, 7], "cpu")
    assert got == {"input_ids": [5, 6, 7], "position_ids": [0, 1, 2]}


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

    modes: list[str | None] = []

    @contextmanager
    def ctx(template: Any, mode: str | None = None) -> Iterator[None]:
        modes.append(mode)  # encode: "transformers"; scoring: the trainer's own mode (None)
        yield

    def encode(inputs: Any) -> dict[str, list[int]]:
        assert modes[-1] == "transformers"
        text = inputs["messages"][-1]["content"]
        return {"input_ids": [2 + (ord(c) % 20) for c in text] + [3]}

    def data_collator(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        assert modes[-1] is None and len(batch) == 1  # like gkd_trainer.py:282-286, one sequence
        ids = torch.tensor([batch[0]["input_ids"]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}

    tok = _Tok()
    return SimpleNamespace(
        custom_metrics={"train": defaultdict(_Mean)},
        _logs={"prompt": deque(), "completion": deque()},
        template=SimpleNamespace(tokenizer=tok, encode=encode, data_collator=data_collator),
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
    assert len(cb._prompts) == 3
    info = json.loads((tmp_path / "out" / "cxv_probe.json").read_text())
    assert info["probe_n"] == 3 and info["kl_step0"] == pytest.approx(0.0, abs=1e-6)
    assert info["probe_len_step0"] >= 1 and cb._len0 == info["probe_len_step0"]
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


# --- reply-length collapse flag ------------------------------------------------------------------


def _len_log(cb: Any, trainer: Any, words: int, step: int) -> dict[str, list[float]]:
    trainer._logs["completion"].extend([" ".join(["w"] * words)] * 2)
    cb.on_step_end(cb.args, SimpleNamespace(global_step=step), SimpleNamespace(should_log=True))
    out = _flush(trainer)
    cb.on_log(cb.args, None, None)
    trainer._logs["completion"].clear()
    return out


def _len_cb(
    swift_stub: dict[str, Any], tmp_path: Path, len0: float | None, **kw: Any
) -> tuple[Any, Any]:
    cb, trainer = _callback(swift_stub, tmp_path, kl_every=0, **kw)
    cb._len0 = len0
    return cb, trainer


def test_length_flag_helper() -> None:
    m = _load()
    assert m.length_flag(50, None, 0.6, 2, 1) == ({}, 1)
    assert m.length_flag(50, 0, 0.6, 2, 1) == ({}, 1)
    out, n = m.length_flag(30, 100, 0.6, 2, 0)
    assert out == {"completion_len_ratio": 0.3, "len_collapse_flag": 0.0} and n == 1


def test_len_ratio_and_flag_after_consecutive_low_logs(
    swift_stub: dict[str, Any], tmp_path: Path
) -> None:
    cb, trainer = _len_cb(swift_stub, tmp_path, 10.0)
    first = _len_log(cb, trainer, 5, 5)  # ratio 0.5 < 0.6: one low log
    assert first["cxv/completion_len_ratio"] == [0.5] and first["cxv/len_collapse_flag"] == [0.0]
    second = _len_log(cb, trainer, 4, 10)  # second consecutive low log
    assert second["cxv/completion_len_ratio"] == [0.4] and second["cxv/len_collapse_flag"] == [1.0]
    assert _len_log(cb, trainer, 3, 15)["cxv/len_collapse_flag"] == [1.0]  # stays set while low


def test_len_flag_resets_when_ratio_recovers(swift_stub: dict[str, Any], tmp_path: Path) -> None:
    cb, trainer = _len_cb(swift_stub, tmp_path, 10.0)
    assert _len_log(cb, trainer, 5, 5)["cxv/len_collapse_flag"] == [0.0]
    ok = _len_log(cb, trainer, 8, 10)  # 0.8: recovered, count back to 0
    assert ok["cxv/completion_len_ratio"] == [0.8] and ok["cxv/len_collapse_flag"] == [0.0]
    assert _len_log(cb, trainer, 5, 15)["cxv/len_collapse_flag"] == [0.0]  # one low log again
    assert _len_log(cb, trainer, 5, 20)["cxv/len_collapse_flag"] == [1.0]
    assert _len_log(cb, trainer, 10, 25)["cxv/len_collapse_flag"] == [0.0]  # ratio 1.0 clears it


def test_len_flag_disabled_still_reports_ratio(swift_stub: dict[str, Any], tmp_path: Path) -> None:
    cb, trainer = _len_cb(swift_stub, tmp_path, 10.0, len_flag_ratio=0)
    for step in (5, 10, 15):
        out = _len_log(cb, trainer, 1, step)
        assert out["cxv/completion_len_ratio"] == [0.1] and out["cxv/len_collapse_flag"] == [0.0]


@pytest.mark.parametrize("len0", [None, 0.0])
def test_no_step0_length_logs_neither_key(
    swift_stub: dict[str, Any], tmp_path: Path, len0: float | None
) -> None:
    cb, trainer = _len_cb(swift_stub, tmp_path, len0)
    out = _len_log(cb, trainer, 1, 5)
    assert "cxv/completion_len_mean" in out
    assert "cxv/completion_len_ratio" not in out and "cxv/len_collapse_flag" not in out


def test_no_probe_warns_once(
    swift_stub: dict[str, Any], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cb, trainer = _callback(swift_stub, tmp_path, kl_every=0)
    with caplog.at_level("WARNING", logger="cxv_opsd_metrics"):
        cb.on_train_begin(cb.args, None, None)
        _len_log(cb, trainer, 1, 5)
        _len_log(cb, trainer, 1, 10)
    assert sum("no step-0 probe length" in r.message for r in caplog.records) == 1


# --- Qwen3.5 under ms-swift's post-encode hook (the 3.1 probe crash) ----------------------------


def _tiny_qwen35(torch: Any, transformers: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    modeling = "transformers.models.qwen3_5.modeling_qwen3_5"
    if not torch.cuda.is_available() and modeling not in sys.modules:
        # The swift image has the CUDA-only causal_conv1d / fla kernels; transformers picks them
        # when they import (scripts/gb10/smoke_cpu_kernels.py). On CPU use the torch paths.
        for name in ("causal_conv1d", "fla"):
            monkeypatch.setitem(sys.modules, name, None)
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("transformers without Qwen3.5")
    text = {
        "vocab_size": 64,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
        },
    }
    vision = {"depth": 1, "hidden_size": 64, "intermediate_size": 128, "num_heads": 2,
              "out_hidden_size": 128}  # fmt: skip
    cfg = transformers.Qwen3_5Config(text_config=text, vision_config=vision)
    torch.manual_seed(0)
    return transformers.Qwen3_5ForConditionalGeneration(cfg).eval()


class _HookedWrapper:
    """Stands in for the PEFT model that ms-swift hooks: ``generate`` reaches the inner model
    without the hook (as ``PeftModel.generate`` does); a call goes through the hook."""

    def __init__(self, torch: Any, inner: Any) -> None:
        class Wrapper(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, **kwargs: Any) -> Any:
                return self.inner(**kwargs)

        def post_encode_hook(module: Any, args: Any, kwargs: dict[str, Any]) -> Any:
            # swift/template/base.py:1872-1888 with Qwen2VLTemplate._post_encode in training
            # (swift/template/templates/qwen.py:479-493): input_ids -> inputs_embeds, and only
            # whitelisted keys survive.
            keep = {"attention_mask", "position_ids", "logits_to_keep", "mm_token_type_ids"}
            embed = inner.model.language_model.embed_tokens
            new = {"inputs_embeds": embed(kwargs["input_ids"])}
            new.update({k: v for k, v in kwargs.items() if k in keep})
            return args, new

        self.module = Wrapper()
        self.module.register_forward_pre_hook(post_encode_hook, with_kwargs=True)


def test_completion_logits_qwen35_after_generate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 3.1 probe crash: after ``generate`` (batch > 1) a bare ``input_ids`` call through the
    hook builds M-RoPE positions from the stale ``rope_deltas`` and fails in
    ``apply_rotary_pos_emb``; the trainer-shaped inputs (explicit M-RoPE ``position_ids``, as the
    Qwen3.5 template's collator adds them) score correctly."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    m = _load()
    inner = _tiny_qwen35(torch, transformers, monkeypatch)
    model = _HookedWrapper(torch, inner).module
    prompts = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]])
    with torch.no_grad(), m.kept_rope_deltas(inner):
        inner.generate(input_ids=prompts, attention_mask=torch.ones_like(prompts),
                       do_sample=False, max_new_tokens=3, pad_token_id=0)  # fmt: skip
        assert inner.model.rope_deltas.shape == (2, 1)
        ids = torch.tensor([[5, 6, 7, 8, 20, 21, 22]])
        with pytest.raises(RuntimeError, match="must match"):  # the probe's old call
            model(input_ids=ids, use_cache=False, logits_to_keep=4)
        t = ids.shape[1]
        inputs = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "position_ids": torch.arange(t).view(1, 1, t).expand(3, 1, t),
        }
        got = m.completion_logits(model, inputs, 3)
        want = inner(input_ids=ids, use_cache=False).logits[0, -4:-1]
    assert inner.model.rope_deltas is None  # kept_rope_deltas put back the start value
    assert got.shape == (3, 64)
    assert torch.allclose(got, want, atol=1e-5)


def test_kept_rope_deltas_restores_only_owners() -> None:
    """Only modules that hold ``rope_deltas`` themselves are restored. A PEFT-style wrapper whose
    ``__getattr__`` forwards to the base model must not get its own (shadowing) copy."""
    torch = pytest.importorskip("torch")
    m = _load()

    class Inner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rope_deltas: Any = None

    class Forwarding(torch.nn.Module):  # PeftModel / LoraModel forward unknown attributes
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.base_model = base

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.base_model, name)

    inner = Inner()
    wrapper = Forwarding(inner)
    assert hasattr(wrapper, "rope_deltas") and "rope_deltas" not in vars(wrapper)
    with m.kept_rope_deltas(wrapper):
        inner.rope_deltas = torch.zeros(8, 1)  # what generate leaves behind
    assert inner.rope_deltas is None
    assert "rope_deltas" not in vars(wrapper)
