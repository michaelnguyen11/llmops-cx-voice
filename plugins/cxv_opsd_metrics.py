"""ms-swift external plugin: per-step OPSD metrics to MLflow (roadmap step 1, item 1).

Enable in an OPSD config (``configs/swift/opsd-*.yaml``)::

    external_plugins: [plugins/gb10_conv3d_no_cudnn.py, plugins/cxv_opsd_metrics.py]
    callbacks: [cxv_opsd_metrics]
    log_completions: true

How it uses ms-swift (pinned commit 93e0f54):

- ``callbacks`` names are looked up in ``swift.callbacks.callbacks_map`` when the trainer is
  built (``swift/trainers/mixin.py:158-162``, ``swift/trainers/arguments.py:177``); external
  plugins are imported first, in argument post-init (``swift/arguments/base_args/base_args.py:
  182,235``). This file adds ``cxv_opsd_metrics`` to that map; the class follows
  ``swift/callbacks/base.py`` (``__init__(args, trainer)``).
- Metrics go through ms-swift's own logging: values put in ``trainer.custom_metrics['train']``
  (``MeanMetric``, ``swift/trainers/mixin.py:111-114``) are merged into every log by
  ``SwiftMixin.log`` (``mixin.py:1120-1125``), which ``GKDTrainer.log`` calls
  (``swift/rlhf_trainers/gkd_trainer.py:503-511``). From there HF's ``MLflowCallback``
  (``report_to: [mlflow]``) logs them with the step, so they land in the ms-swift child run of
  ``cxv train run`` next to ``loss``. A key with no value in a log interval is dropped
  (``mixin.py:1114-1116``).
- Rollouts: with ``log_completions: true`` the GKD trainer keeps every on-policy completion
  of the interval in ``trainer._logs['completion']`` (``gkd_trainer.py:259-268``) and clears it
  after each log (``gkd_trainer.py:516-528``); it also writes them to
  ``<output_dir>/completions.jsonl``. HF calls ``on_step_end`` of every callback before
  ``_maybe_log_save_evaluate``, and ``DefaultFlowCallback`` (first in the list) has already set
  ``control.should_log``, so the stats of the interval are flushed in the same step's log.

Metrics (``cxv/`` prefix; lengths in tokens of the training tokenizer):

- ``cxv/completion_len_mean``, ``_len_p50``, ``_len_p90``, ``_truncated_share`` (share at
  ``max_completion_length``), ``_markdown_share``, ``_slop_share``, ``_slop_per_100``,
  ``_n``: over the on-policy completions of the log interval. Markdown and slop use
  ``cx_voice.eval.reply_checks``, the same code as L1.
- ``cxv/probe_kl``: KL(policy || reference) per completion token on a fixed probe set
  (``cx_voice.eval.probe``, 200 prompts), every ``CXV_KL_EVERY`` (50) steps. The reference is
  the trainable weights at the start of training: with ``cxv train run --adapter <voice>`` that
  is the voice SFT LoRA (``adapters`` resumes it), with no adapter it is the base model. The
  policy samples one completion per prompt (temperature 1, fixed seed, ``max_completion_length``
  tokens, RNG state restored afterwards); both models score it, and the exact full-vocabulary
  KL of the next-token distributions is averaged over completion tokens (``cxv/probe_kl``)
  and summed per completion (``cxv/probe_kl_seq``, mean over prompts). ``cxv/probe_len_mean``
  is the mean probe completion length. ``cxv/probe_kl_step0`` (should be ~0) checks the
  set-up at step 0. The reference forward swaps the start weights in and back (bf16 copies,
  exact); the probe runs in eval mode without gradient checkpointing.

Environment (all optional): ``CXV_KL_EVERY`` (50; 0 turns the probe off), ``CXV_KL_PROBE_N``
(200), ``CXV_KL_GEN_BATCH`` (8), ``CXV_KL_SCORE_BATCH`` (4), ``CXV_KL_AT_START`` (1),
``CXV_KL_SEED`` (1234), ``CXV_KL_PROBE_FILE`` (a JSONL of rows with ``messages`` to select
from instead of the training dataset), ``CXV_SLOP_PHRASES`` (default
``resources/slop_phrases.txt``). The probe digest and size are MLflow tags
``cxv.probe_sha256`` / ``cxv.probe_n`` and ``<output_dir>/cxv_probe.json``.

Runs only inside the swift image; host code never imports it. The torch helpers are tested on
CPU by ``tests/test_opsd_metrics_plugin.py`` (skipped without torch).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from cx_voice.eval.probe import (  # noqa: E402  (after the sys.path line)
    PROBE_N,
    probe_digest,
    read_jsonl,
    select_probe,
)
from cx_voice.eval.reply_checks import (  # noqa: E402
    SLOP_PHRASES_PATH,
    load_slop_patterns,
    reply_stats,
)

CALLBACK_NAME = "cxv_opsd_metrics"
PREFIX = "cxv/"
MAX_REF_PARAMS = 1_000_000_000  # a LoRA is far below; full fine-tuning would copy the model

log = logging.getLogger("cxv_opsd_metrics")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


# --- torch helpers (CPU-tested) ----------------------------------------------------------------


def token_kl(policy_logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per position over the vocabulary (last dim), computed in float32."""
    logp = torch.log_softmax(policy_logits.float(), dim=-1)
    logq = torch.log_softmax(ref_logits.float(), dim=-1)
    return (logp.exp() * (logp - logq)).sum(dim=-1)


def snapshot(params: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """CPU copies of the parameters (the reference weights)."""
    return [p.detach().to("cpu", copy=True) for p in params]


@contextmanager
def swapped(params: Sequence[torch.Tensor], weights: Sequence[torch.Tensor]) -> Iterator[None]:
    """Load ``weights`` into ``params`` in place and restore the current values on exit."""
    if len(params) != len(weights):
        raise ValueError(f"{len(params)} parameters but {len(weights)} reference tensors")
    with torch.no_grad():
        current = snapshot(params)
        try:
            for p, w in zip(params, weights, strict=True):
                p.copy_(w.to(p.device, p.dtype))
            yield
        finally:
            for p, w in zip(params, current, strict=True):
                p.copy_(w.to(p.device, p.dtype))


def completion_length(tokens: Sequence[int], stop_ids: set[int], pad_id: int | None) -> int:
    """Generated tokens up to and including the first stop token (padding excluded)."""
    for i, t in enumerate(tokens):
        if t in stop_ids:
            return i + 1
    n = len(tokens)
    while pad_id is not None and n and tokens[n - 1] == pad_id:
        n -= 1
    return n


def completion_logits(model: Any, ids: torch.Tensor, n_completion: int) -> torch.Tensor:
    """Logits predicting each of the last ``n_completion`` tokens of the 1-D ``ids``."""
    out = model(input_ids=ids[None], use_cache=False)
    return out.logits[0, -n_completion - 1 : -1]


def sequence_kl(
    policy: torch.Tensor, ref: torch.Tensor
) -> tuple[float, int]:  # (summed KL, tokens)
    kl = token_kl(policy, ref)
    return float(kl.sum()), int(kl.numel())


# --- the callback (needs ms-swift) --------------------------------------------------------------


def _build_callback() -> type | None:
    try:
        from swift.callbacks import callbacks_map
        from swift.callbacks.base import TrainerCallback
        from swift.template import TemplateInputs
        from swift.trainers import disable_gradient_checkpointing
    except ImportError:  # host tests: torch helpers only
        return None

    class OpsdMetricsCallback(TrainerCallback):  # type: ignore[misc,valid-type]
        def __init__(self, args: Any, trainer: Any) -> None:
            super().__init__(args, trainer)
            slop = Path(os.environ.get("CXV_SLOP_PHRASES", "") or SLOP_PHRASES_PATH)
            self.patterns = load_slop_patterns(slop)
            self.max_len = getattr(args, "max_completion_length", None)
            self.kl_every = _env_int("CXV_KL_EVERY", 50)
            self.probe_n = _env_int("CXV_KL_PROBE_N", PROBE_N)
            self.gen_batch = max(1, _env_int("CXV_KL_GEN_BATCH", 8))
            self.score_batch = max(1, _env_int("CXV_KL_SCORE_BATCH", 4))
            self.seed = _env_int("CXV_KL_SEED", 1234)
            self._cursor = 0
            self._pending: list[tuple[str, int]] = []
            self._params: list[torch.Tensor] = []
            self._ref: list[torch.Tensor] = []
            self._prompts: list[list[int]] = []
            if not getattr(args, "log_completions", False):
                log.warning("cxv_opsd_metrics: log_completions is off; no completion metrics")

        # -- helpers --
        @property
        def _model(self) -> Any:
            return self.trainer.accelerator.unwrap_model(self.trainer.model)

        @property
        def _tokenizer(self) -> Any:
            return self.trainer.template.tokenizer

        def _put(self, key: str, value: float) -> None:
            self.trainer.custom_metrics["train"][PREFIX + key].update(value)

        def _probe_rows(self) -> list[dict[str, Any]]:
            path = os.environ.get("CXV_KL_PROBE_FILE", "").strip()
            if path:
                return read_jsonl([Path(path)])
            ds = self.trainer.train_dataset
            cols = [c for c in ("messages", "teacher_prompt") if c in ds.column_names]
            return [dict(r) for r in ds.select_columns(cols)]

        def _encode(self, messages: list[dict[str, str]]) -> list[int]:
            template = self.trainer.template
            with self.trainer._template_context(template, mode="transformers"):
                enc = template.encode(TemplateInputs.from_dict({"messages": messages}))
            return list(enc["input_ids"])

        def _tag(self, tags: dict[str, str]) -> None:
            try:
                import mlflow

                if mlflow.active_run() is not None:
                    mlflow.set_tags(tags)
            except Exception as exc:  # metrics must never stop training
                log.warning("cxv_opsd_metrics: could not set MLflow tags: %s", exc)

        # -- events --
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if self.kl_every <= 0:
                return
            self._params = [p for p in self._model.parameters() if p.requires_grad]
            numel = sum(p.numel() for p in self._params)
            if numel > MAX_REF_PARAMS:
                log.warning("cxv_opsd_metrics: %d trainable parameters; KL probe off", numel)
                self.kl_every, self._params = 0, []
                return
            self._ref = snapshot(self._params)
            probe = select_probe(self._probe_rows(), self.probe_n)
            self._prompts = [self._encode(m) for m in probe]
            digest = probe_digest(probe)
            info = {"probe_sha256": digest, "probe_n": len(probe), "kl_every": self.kl_every}
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.output_dir) / "cxv_probe.json").write_text(json.dumps(info, indent=2))
            self._tag({"cxv.probe_sha256": digest, "cxv.probe_n": str(len(probe))})
            log.info("cxv_opsd_metrics: probe %s (%d prompts)", digest[:12], len(probe))
            if os.environ.get("CXV_KL_AT_START", "1") != "0":
                for key, value in self._probe_kl().items():
                    self._put(f"{key}_step0", value)

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            logs = getattr(self.trainer, "_logs", None)
            if logs is not None and "completion" in logs:
                items = list(logs["completion"])
                if len(items) < self._cursor:
                    self._cursor = 0
                tok = self._tokenizer
                for text in items[self._cursor :]:
                    text = text if isinstance(text, str) else str(text)
                    self._pending.append((text, len(tok(text, add_special_tokens=False).input_ids)))
                self._cursor = len(items)
            if control.should_log and self._pending:
                stats = reply_stats(self._pending, self.patterns, self.max_len)
                if stats is not None:
                    for key, value in stats.as_metrics("completion_").items():
                        self._put(key, value)
                self._pending = []
            step = state.global_step
            if self.kl_every > 0 and self._prompts and step > 0 and step % self.kl_every == 0:
                for key, value in self._probe_kl().items():
                    self._put(key, value)

        def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            # GKDTrainer.log clears trainer._logs right after the callbacks ran.
            self._cursor = 0

        # -- the probe --
        def _generate(self, model: Any) -> list[tuple[list[int], list[int]]]:
            tok = self._tokenizer
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            gen_cfg = getattr(model, "generation_config", None)
            eos = getattr(gen_cfg, "eos_token_id", None) or tok.eos_token_id
            stop = set(eos if isinstance(eos, list) else [eos])
            device = next(model.parameters()).device
            out: list[tuple[list[int], list[int]]] = []
            for i in range(0, len(self._prompts), self.gen_batch):
                batch = self._prompts[i : i + self.gen_batch]
                width = max(len(p) for p in batch)
                ids = torch.tensor([[pad] * (width - len(p)) + p for p in batch], device=device)
                mask = torch.tensor(
                    [[0] * (width - len(p)) + [1] * len(p) for p in batch], device=device
                )
                gen = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    max_new_tokens=self.max_len or 256,
                    use_cache=True,
                    pad_token_id=pad,
                    eos_token_id=list(stop),
                )
                for prompt, row in zip(batch, gen[:, width:].tolist(), strict=True):
                    n = completion_length(row, stop, pad)
                    if n:
                        out.append((prompt, row[:n]))
            return out

        def _probe_kl(self) -> dict[str, float]:
            model = self._model
            was_training = model.training
            device = next(model.parameters()).device
            devices = [device] if device.type == "cuda" else []
            gc = getattr(self.args, "gradient_checkpointing_kwargs", None)
            model.eval()
            try:
                with (
                    torch.no_grad(),
                    torch.random.fork_rng(devices=devices),
                    disable_gradient_checkpointing(model, gc),
                ):
                    torch.manual_seed(self.seed)
                    seqs = self._generate(model)
                    total, tokens, per_seq = 0.0, 0, []
                    for i in range(0, len(seqs), self.score_batch):
                        chunk = seqs[i : i + self.score_batch]
                        full = [torch.tensor(p + c, device=device) for p, c in chunk]
                        pol = [
                            completion_logits(model, ids, len(c))
                            for ids, (_, c) in zip(full, chunk, strict=True)
                        ]
                        with swapped(self._params, self._ref):
                            for ids, (_, c), lp in zip(full, chunk, pol, strict=True):
                                s, k = sequence_kl(lp, completion_logits(model, ids, len(c)))
                                total, tokens = total + s, tokens + k
                                per_seq.append(s)
                        del pol
            finally:
                if was_training:
                    model.train()
            if not seqs or not tokens:
                return {}
            return {
                "probe_kl": total / tokens,
                "probe_kl_seq": sum(per_seq) / len(per_seq),
                "probe_len_mean": tokens / len(seqs),
            }

    callbacks_map[CALLBACK_NAME] = OpsdMetricsCallback
    return OpsdMetricsCallback


OpsdMetricsCallback = _build_callback()

__all__ = [
    "CALLBACK_NAME",
    "OpsdMetricsCallback",
    "completion_length",
    "completion_logits",
    "sequence_kl",
    "snapshot",
    "swapped",
    "token_kl",
]
