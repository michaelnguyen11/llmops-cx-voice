"""ms-swift external plugin: per-step OPSD metrics to MLflow (roadmap step 1, task 3.5).

Enable in an OPSD config (``configs/swift/opsd-*.yaml``)::

    external_plugins: [plugins/gb10_conv3d_no_cudnn.py, plugins/cxv_opsd_metrics.py]
    callbacks: [cxv_opsd_metrics]
    log_completions: true

Settings come from ``configs/train/opsd-metrics.yaml`` (the queue mounts ``configs/`` read-only in
the swift container). The queue passes only an allowlist of variables into a job container
(``ops/launcher.py``: ``container_env``, ``settings_env`` and ``JOB_PASSTHROUGH``), which does not
include ``CXV_OPSD_METRICS_SETTINGS`` (guarded by ``tests/ops/test_launcher.py``); only the
smoke (``scripts/gb10/smoke_opsd_tiny.py``) sets it, to its own small probe settings. Off
switches: remove the ``callbacks`` line (no metrics at all) or set ``kl_every: 0`` there (no
probe).

How it uses ms-swift (pinned commit 93e0f54):

- ``callbacks`` names are looked up in ``swift.callbacks.callbacks_map`` when the trainer is
  built (``swift/trainers/mixin.py:125-135,158-162``, ``swift/trainers/arguments.py:177``);
  external plugins are imported first, in argument post-init
  (``swift/arguments/base_args/base_args.py:182,235``). This file adds ``cxv_opsd_metrics`` to
  that map; the class follows ``swift/callbacks/base.py`` (``__init__(args, trainer)``).
- Metrics go through ms-swift's own logging: values put in ``trainer.custom_metrics['train']``
  (``MeanMetric``, ``swift/trainers/mixin.py:111-114``) are merged into every log by
  ``SwiftMixin.log`` (``mixin.py:1120-1125``), which ``GKDTrainer.log`` calls
  (``swift/rlhf_trainers/gkd_trainer.py:503-511``). From there HF's ``MLflowCallback``
  (``report_to: [mlflow]``) logs them with the step, in the ms-swift child run of
  ``cxv train run``. A key with no value in a log interval is dropped (``mixin.py:1114-1116``).
- Rollouts: with ``log_completions: true`` the GKD trainer keeps every on-policy completion of
  the interval in ``trainer._logs['completion']`` (``gkd_trainer.py:259-268``, a deque with no
  ``maxlen``, ``:488-491``) and clears it after each log (``gkd_trainer.py:516-528``), after the
  callbacks' ``on_log``. HF calls ``on_step_end`` of every callback before
  ``_maybe_log_save_evaluate``; the flow callback comes first in the list, so
  ``control.should_log`` is already set and the interval's stats go into the same step's log.
  Completions after the last log of a run are not counted (none with 500 steps / 5).

Metrics (``cxv/`` prefix):

- ``cxv/completion_len_mean``, ``_len_p50``, ``_len_p90``, ``_truncated_share``,
  ``_markdown_share``, ``_slop_share``, ``_slop_per_100``, ``_n``: over the on-policy completions
  of the log interval. Lengths re-tokenize the decoded text with the training tokenizer, so they
  (and ``truncated_share``, length >= ``max_completion_length``) can be off by a token or two.
  Markdown and slop use ``cx_voice.eval.reply_checks``, the same code as L1.
- ``cxv/completion_len_ratio``: ``completion_len_mean`` / the step-0 probe length
  (``cxv/probe_len_mean_step0``, also ``probe_len_step0`` in ``cxv_probe.json``), logged with every
  completion log once the step-0 length is known and > 0. ``cxv/len_collapse_flag``: 1.0 when the
  ratio has been below ``len_flag_ratio`` (0.6) for ``len_flag_logs`` (2) consecutive completion
  logs, else 0.0 (``len_flag_ratio: 0`` disables it). It only reports and never stops training; the
  orchestrator's MLflow watcher alerts on ``cxv/len_collapse_flag == 1``. Without a step-0 probe
  (``kl_at_start: false``, ``kl_every: 0``, a resumed run, no probe rows) neither key is logged and
  a warning is written once. The two sides are measured differently: the numerator is the
  re-tokenized reply text above (no end-of-turn token); the denominator counts the probe's generated
  ids up to and including the stop token. So the ratio reads about L/(L+1) low, 1-2% at CX reply
  lengths: negligible against the 0.6 threshold. The flag does not latch: it drops back to 0.0 when
  the ratio recovers, so alert on any 1.0. A missing key after the first log means not measured,
  not healthy.
- ``cxv/probe_kl``: KL(policy || reference) per completion token on a fixed probe
  (``cx_voice.eval.probe``, 200 prompts), every ``kl_every`` (100) steps. The reference is the
  trainable weights at the start of training: with ``cxv train run --adapter <voice>`` that is the
  voice SFT LoRA (``adapters`` resumes it as trainable, ``swift/pipelines/train/tuner.py:395-401``);
  with no adapter it is the base model. A run resumed with ``resume_from_checkpoint`` would start
  from the checkpoint, so the probe is turned off then (``cxv train run`` refuses that key anyway).
  The policy samples one completion per prompt (temperature 1, top-p 1, no top-k, seed from the
  settings; the training RNG state is restored afterwards), and both models score it. The exact
  full-vocabulary KL of the next-token distributions is averaged over completion tokens
  (``cxv/probe_kl``) and summed per completion (``cxv/probe_kl_seq``, mean over prompts).
  ``cxv/probe_len_mean`` is the mean probe completion length. ``cxv/probe_kl_step0`` (~0
  expected) checks the set-up and is logged at MLflow step 0; the same value is written to
  ``<output_dir>/cxv_probe.json`` as ``kl_step0`` (``null`` when not measured), where the smoke
  checks it. The reference forward swaps the
  start weights in and back (exact copies in the parameter dtype); scoring keeps only the
  completion positions' logits (``logits_to_keep``) for 4 sequences at a time. Each scoring
  forward gets the inputs the GKD trainer gives its own forwards: the template's data collator
  in the trainer's template context (``gkd_trainer.py:282-286``) minus ``labels`` (``:142``). For
  Qwen3.5 that is the M-RoPE ``position_ids`` (``swift/template/templates/qwen.py:547-562``); a
  bare ``input_ids`` call crashed in ``apply_rotary_pos_emb`` (see :func:`completion_logits`).
  One difference is removed: for a batch of one sequence the collator also adds packed-sequence
  keys (``cu_seq_lens_*``, ``max_length_*``; ``qwen.py:559-561``,
  ``swift/utils/transformers_utils.py:358-374``) that the trainer's batches
  (``per_device_train_batch_size`` > 1) never get; with them the GPU would run fla's varlen
  kernel in the linear-attention layers (``modeling_qwen3_5.py:518,531`` pass ``cu_seq_lens_q``
  on). The probe drops them (:data:`PACKED_KEYS`): one sequence ``[0, T]`` is the same
  computation, and the probe then runs the trainer's kernels.
  ``probe_kl`` is
  comparable only between runs with the same ``cxv.probe_sha256`` (the probe is drawn from the
  training rows of the dataset version).

Tags: ``cxv.probe_sha256``, ``cxv.probe_n``, ``cxv.opsd_metrics_config_sha256``; also
``<output_dir>/cxv_probe.json``.

Runs only inside the swift image; host code never imports it. torch is imported lazily so the
callback's bookkeeping is tested without it (``tests/test_opsd_metrics_plugin.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from cx_voice.eval.probe import (  # noqa: E402  (after the sys.path line)
    PROBE_N,
    probe_digest,
    read_jsonl,
    select_probe,
)
from cx_voice.eval.reply_checks import load_slop_patterns, reply_stats  # noqa: E402

CALLBACK_NAME = "cxv_opsd_metrics"
PREFIX = "cxv/"
SETTINGS_PATH = _REPO / "configs" / "train" / "opsd-metrics.yaml"
# Smoke only: scripts/gb10/smoke_opsd_tiny.py points this at its own small probe settings. The
# queue passes only an allowlist into a job container (ops/launcher.py container_env,
# settings_env, JOB_PASSTHROUGH) that excludes it, so queued runs always read SETTINGS_PATH; the
# settings sha is tagged either way.
SETTINGS_ENV = "CXV_OPSD_METRICS_SETTINGS"
# Packed-sequence keys the Qwen-VL collator adds for a one-sequence batch (qwen.py:559-561); the
# trainer's multi-sequence batches never carry them, so the probe drops them (module docstring).
PACKED_KEYS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"})
SCORE_BATCH = 4  # sequences whose completion logits are held at once while scoring
MAX_REF_PARAMS = 1_000_000_000  # a LoRA is far below; full fine-tuning would copy the model

log = logging.getLogger("cxv_opsd_metrics")


# --- settings -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricsSettings:
    kl_every: int = 100
    kl_at_start: bool = True
    probe_n: int = PROBE_N
    probe_file: str | None = None
    gen_batch: int = 8
    seed: int = 1234
    slop_phrases: str = "resources/slop_phrases.txt"
    len_flag_ratio: float = 0.6
    len_flag_logs: int = 2


def settings_path(environ: Mapping[str, str] | None = None) -> Path:
    """``$CXV_OPSD_METRICS_SETTINGS`` when set (the smoke), else :data:`SETTINGS_PATH`."""
    env = os.environ if environ is None else environ
    return Path(env.get(SETTINGS_ENV) or SETTINGS_PATH)


def load_metrics_settings(path: Path = SETTINGS_PATH) -> tuple[MetricsSettings, str]:
    """Settings and the file's sha256. Unknown keys and wrong types are errors."""
    import yaml

    raw_bytes = path.read_bytes()
    raw = yaml.safe_load(raw_bytes) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: expected a mapping")
    known = {f.name: f for f in fields(MetricsSettings)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}")
    for key, value in raw.items():
        want = {
            "int": int,
            "bool": bool,
            "str": str,
            "float": (int, float),
            "str | None": (str, type(None)),
        }[str(known[key].type)]
        if isinstance(value, bool) and want is not bool or not isinstance(value, want):
            raise ValueError(f"{path}: {key} has the wrong type ({value!r})")
    s = MetricsSettings(**raw)
    if s.kl_every < 0 or s.probe_n < 1 or s.gen_batch < 1:
        raise ValueError(f"{path}: kl_every >= 0, probe_n >= 1 and gen_batch >= 1 are required")
    if not 0 <= s.len_flag_ratio < 1 or s.len_flag_logs < 1:
        raise ValueError(f"{path}: 0 <= len_flag_ratio < 1 and len_flag_logs >= 1 are required")
    return s, hashlib.sha256(raw_bytes).hexdigest()


def length_flag(
    mean_len: float, len0: float | None, threshold: float, need: int, low_logs: int
) -> tuple[dict[str, float], int]:
    """Metrics ``completion_len_ratio`` / ``len_collapse_flag`` for one completion log, and the new
    count of consecutive low logs. No step-0 length (None or <= 0): no metrics, count unchanged.
    ``threshold`` 0 disables the flag (the ratio is still reported)."""
    if len0 is None or len0 <= 0:
        return {}, low_logs
    ratio = mean_len / len0
    low_logs = low_logs + 1 if threshold > 0 and ratio < threshold else 0
    flag = 1.0 if threshold > 0 and low_logs >= need else 0.0
    return {"completion_len_ratio": ratio, "len_collapse_flag": flag}, low_logs


# --- torch helpers (CPU-tested) ----------------------------------------------------------------


def token_kl(policy_logits: Any, ref_logits: Any) -> Any:
    """KL(p || q) per position over the vocabulary (last dim), computed in float32."""
    import torch

    logp = torch.log_softmax(policy_logits.float(), dim=-1)
    logq = torch.log_softmax(ref_logits.float(), dim=-1)
    return (logp.exp() * (logp - logq)).sum(dim=-1)


def snapshot(params: Sequence[Any]) -> list[Any]:
    """CPU copies of the parameters (the reference weights)."""
    return [p.detach().to("cpu", copy=True) for p in params]


@contextmanager
def swapped(params: Sequence[Any], weights: Sequence[Any]) -> Iterator[None]:
    """Load ``weights`` into ``params`` in place and restore the current values on exit."""
    import torch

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


def completion_logits(model: Any, inputs: Mapping[str, Any], n_completion: int) -> Any:
    """Logits predicting each of the last ``n_completion`` tokens of the one sequence in ``inputs``.

    ``inputs`` are the model's forward kwargs for one sequence, built the way the GKD trainer
    builds them (``OpsdMetricsCallback._forward_inputs``), not a bare ``input_ids``. With
    Qwen3.5 under ms-swift a bare call crashes: the template's post-encode hook
    (``swift/template/base.py:1872-1888``, registered on the PEFT model in training,
    ``swift/trainers/mixin.py:1071``) swaps ``input_ids`` for ``inputs_embeds``
    (``swift/template/templates/qwen.py:479-493``), so transformers builds the M-RoPE positions
    from ``model.rope_deltas`` (``modeling_qwen3_5.py:1491-1501``), which the probe's
    ``generate`` left at shape ``[gen_batch, 1]`` (``:1828-1832``);
    ``repeat_interleave(1 // gen_batch)`` gives a batch of 0 and ``apply_rotary_pos_emb`` fails.
    Explicit ``position_ids`` skip that branch (``:1551``).

    Asks the model for the last ``n_completion + 1`` positions only (``logits_to_keep``), so the
    full ``[T, vocab]`` tensor is never built; the result is a copy, not a view.
    """
    try:
        out = model(**inputs, use_cache=False, logits_to_keep=n_completion + 1)
    except TypeError:  # a model without logits_to_keep
        out = model(**inputs, use_cache=False)
    return out.logits[0, -n_completion - 1 : -1].clone()


@contextmanager
def kept_rope_deltas(model: Any) -> Iterator[None]:
    """Restore every module's ``rope_deltas`` on exit.

    HF ``generate`` on an M-RoPE model sets ``model.model.rope_deltas`` to a ``[batch, 1]``
    tensor (``modeling_qwen3_5.py:1828-1832``); the training forwards never call ``generate``
    (rollouts are vLLM), so the probe puts back what was there (``None``) and leaves no stale
    per-batch state behind. Only modules that hold the attribute themselves (``vars``) are saved:
    ``hasattr`` also matches a PEFT wrapper whose ``__getattr__`` forwards to the base model, and
    setting the value back there would leave a stale shadowing copy on the wrapper.
    """
    saved = [(m, m.rope_deltas) for m in model.modules() if "rope_deltas" in vars(m)]
    try:
        yield
    finally:
        for m, value in saved:
            m.rope_deltas = value


def sequence_kl(policy: Any, ref: Any) -> tuple[float, int]:
    """(summed KL over the completion, completion tokens)."""
    kl = token_kl(policy, ref)
    return float(kl.sum()), int(kl.numel())


# --- the callback (needs ms-swift) --------------------------------------------------------------


def _build_callback() -> type | None:
    try:
        from swift.callbacks import callbacks_map
        from swift.callbacks.base import TrainerCallback
        from swift.template import TemplateInputs
        from swift.trainers import disable_gradient_checkpointing
    except ImportError:  # host: helpers only
        return None

    class OpsdMetricsCallback(TrainerCallback):  # type: ignore[misc,valid-type]
        def __init__(self, args: Any, trainer: Any) -> None:
            super().__init__(args, trainer)
            self.settings, self.settings_sha = load_metrics_settings(settings_path())
            self.patterns = load_slop_patterns(_REPO / self.settings.slop_phrases)
            self.max_len = getattr(args, "max_completion_length", None)
            self.kl_every = self.settings.kl_every
            if getattr(args, "resume_from_checkpoint", None) and self.kl_every:
                log.warning("cxv_opsd_metrics: resumed run, the start weights are not the SFT")
                self.kl_every = 0
            self._cursor = 0
            self._len0: float | None = None  # step-0 probe length (the flag's baseline)
            self._low_logs = 0
            self._pending: list[tuple[str, int]] = []
            self._params: list[Any] = []
            self._ref: list[Any] = []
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

        def _warn_no_len0(self) -> None:
            if not self._len0 or self._len0 <= 0:
                log.warning(
                    "cxv_opsd_metrics: no step-0 probe length; cxv/completion_len_ratio and "
                    "cxv/len_collapse_flag are not logged"
                )

        def _probe_rows(self) -> list[dict[str, Any]]:
            if self.settings.probe_file:
                return read_jsonl([_REPO / self.settings.probe_file])
            ds = self.trainer.train_dataset
            cols = [c for c in ("messages", "teacher_prompt") if c in ds.column_names]
            return [dict(r) for r in ds.select_columns(cols)]

        def _encode(self, messages: list[dict[str, str]]) -> list[int]:
            template = self.trainer.template
            with self.trainer._template_context(template, mode="transformers"):
                enc = template.encode(TemplateInputs.from_dict({"messages": messages}))
            return list(enc["input_ids"])

        def _forward_inputs(self, ids: list[int], device: Any) -> dict[str, Any]:
            """One probe sequence as the GKD trainer feeds the model: collated by the template in
            the trainer's template context (``gkd_trainer.py:282-286``), without ``labels``
            (``gkd_trainer.py:142``). For Qwen3.5 this adds the M-RoPE ``position_ids``,
            ``text_position_ids`` and ``attention_mask``
            (``swift/template/templates/qwen.py:547-562``). The packed-sequence keys of a
            one-sequence batch (:data:`PACKED_KEYS`) are dropped: the trainer's batches never
            have them."""
            template = self.trainer.template
            with self.trainer._template_context(template):
                batch = template.data_collator([{"input_ids": ids}])
            return {
                k: v.to(device) if hasattr(v, "to") else v
                for k, v in batch.items()
                if k != "labels" and k not in PACKED_KEYS
            }

        def _mlflow(self, tags: dict[str, str], metrics: dict[str, float] | None = None) -> None:
            try:
                import mlflow

                if mlflow.active_run() is None:
                    log.warning("cxv_opsd_metrics: no active MLflow run; tags/metrics not logged")
                    return
                mlflow.set_tags(tags)
                if metrics:
                    mlflow.log_metrics(metrics, step=0)
            except Exception as exc:  # metrics must never stop training
                log.warning("cxv_opsd_metrics: MLflow logging failed: %s", exc)

        # -- events --
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            tags = {"cxv.opsd_metrics_config_sha256": self.settings_sha}
            if self.kl_every <= 0:
                self._warn_no_len0()
                self._mlflow(tags)
                return
            self._params = [p for p in self._model.parameters() if p.requires_grad]
            numel = sum(p.numel() for p in self._params)
            if numel > MAX_REF_PARAMS:
                log.warning("cxv_opsd_metrics: %d trainable parameters; KL probe off", numel)
                self.kl_every, self._params = 0, []
                self._warn_no_len0()
                self._mlflow(tags)
                return
            self._ref = snapshot(self._params)
            probe = select_probe(self._probe_rows(), self.settings.probe_n)
            self._prompts = [self._encode(m) for m in probe]
            digest = probe_digest(probe)
            info: dict[str, Any] = {
                "probe_sha256": digest,
                "probe_n": len(probe),
                "kl_every": self.kl_every,
                "kl_step0": None,
                "probe_len_step0": None,
            }
            probe_json = Path(args.output_dir) / "cxv_probe.json"
            probe_json.parent.mkdir(parents=True, exist_ok=True)
            probe_json.write_text(json.dumps(info, indent=2))
            tags.update({"cxv.probe_sha256": digest, "cxv.probe_n": str(len(probe))})
            log.info("cxv_opsd_metrics: probe %s (%d prompts)", digest[:12], len(probe))
            step0 = self._probe_kl() if self.settings.kl_at_start else {}
            if "probe_kl" in step0:  # also on disk: the smoke logs to no tracker and reads it here
                info["kl_step0"] = step0["probe_kl"]
                info["probe_len_step0"] = step0.get("probe_len_mean")
                probe_json.write_text(json.dumps(info, indent=2))
                self._len0 = step0.get("probe_len_mean")
            self._warn_no_len0()
            self._mlflow(tags, {f"{PREFIX}{k}_step0": v for k, v in step0.items()})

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
                    metrics = stats.as_metrics("completion_")
                    for key, value in metrics.items():
                        self._put(key, value)
                    extra, self._low_logs = length_flag(
                        metrics["completion_len_mean"],
                        self._len0,
                        self.settings.len_flag_ratio,
                        self.settings.len_flag_logs,
                        self._low_logs,
                    )
                    for key, value in extra.items():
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
            import torch
            from transformers import GenerationConfig

            tok = self._tokenizer
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            model_cfg = getattr(model, "generation_config", None)
            eos = getattr(model_cfg, "eos_token_id", None) or tok.eos_token_id
            stop = set(eos if isinstance(eos, list) else [eos])
            gen_cfg = GenerationConfig(  # fresh: no repetition penalty, min-p etc. from the model
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                repetition_penalty=1.0,
                max_new_tokens=self.max_len or 256,
                pad_token_id=pad,
                eos_token_id=sorted(stop),
                use_cache=True,
            )
            device = next(model.parameters()).device
            out: list[tuple[list[int], list[int]]] = []
            batch_size = self.settings.gen_batch
            for i in range(0, len(self._prompts), batch_size):
                batch = self._prompts[i : i + batch_size]
                width = max(len(p) for p in batch)
                ids = torch.tensor([[pad] * (width - len(p)) + p for p in batch], device=device)
                mask = torch.tensor(
                    [[0] * (width - len(p)) + [1] * len(p) for p in batch], device=device
                )
                gen = model.generate(input_ids=ids, attention_mask=mask, generation_config=gen_cfg)
                for prompt, row in zip(batch, gen[:, width:].tolist(), strict=True):
                    n = completion_length(row, stop, pad)
                    if n:
                        out.append((prompt, row[:n]))
            return out

        def _probe_kl(self) -> dict[str, float]:
            import torch

            model = self._model
            was_training = model.training
            device = next(model.parameters()).device
            devices = [device] if device.type == "cuda" else []
            gc = getattr(self.args, "gradient_checkpointing_kwargs", None)
            model.eval()
            total, tokens, per_seq = 0.0, 0, []
            try:
                with (
                    torch.no_grad(),
                    torch.random.fork_rng(devices=devices),
                    disable_gradient_checkpointing(model, gc),
                ):
                    torch.manual_seed(self.settings.seed)
                    with kept_rope_deltas(model):
                        seqs = self._generate(model)
                    for i in range(0, len(seqs), SCORE_BATCH):
                        chunk = seqs[i : i + SCORE_BATCH]
                        full = [self._forward_inputs(p + c, device) for p, c in chunk]
                        pol = [
                            completion_logits(model, inputs, len(c))
                            for inputs, (_, c) in zip(full, chunk, strict=True)
                        ]
                        with swapped(self._params, self._ref):
                            for inputs, (_, c), lp in zip(full, chunk, pol, strict=True):
                                s, k = sequence_kl(lp, completion_logits(model, inputs, len(c)))
                                total, tokens = total + s, tokens + k
                                per_seq.append(s)
                        del pol
            finally:
                if was_training:
                    model.train()
            if not per_seq or not tokens:
                return {}
            return {
                "probe_kl": total / tokens,
                "probe_kl_seq": sum(per_seq) / len(per_seq),
                "probe_len_mean": tokens / len(per_seq),
            }

    callbacks_map[CALLBACK_NAME] = OpsdMetricsCallback
    return OpsdMetricsCallback


OpsdMetricsCallback = _build_callback()

__all__ = [
    "CALLBACK_NAME",
    "PACKED_KEYS",
    "MetricsSettings",
    "OpsdMetricsCallback",
    "completion_length",
    "completion_logits",
    "kept_rope_deltas",
    "length_flag",
    "load_metrics_settings",
    "settings_path",
    "sequence_kl",
    "snapshot",
    "swapped",
    "token_kl",
]
