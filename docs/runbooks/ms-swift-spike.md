# ms-swift spike on the GB10 (ADR-012/013)

These are the manual first runs. After MR, the same steps run as `cxv train run configs/swift/<file>.yaml --data vN` (spec §1). Keep the flags here in step with `configs/swift/`.

Goal: prove ms-swift runs SFT and OPSD on the GB10 with Qwen3.5-4B, then check that Qwen4-35B-A3B loads and fits. Run each GPU step through `cxv queue` (one GPU job at a time). Log to MLflow. Ask before any step that runs longer than 2 h.

Flags below come from ms-swift `examples/train/rlhf/opsd/opsd.sh` and `examples/train/rlhf/gkd/teacher_server.sh` (commit 93e0f54, 4.7.0.dev0). Re-check them with `swift rlhf --help` on the pinned version. Every command sets `--use_hf true` (ms-swift defaults to ModelScope) and `--enable_thinking false` (thinking off).

## 0. Environment (record versions in gb10-notes.md)

```bash
scripts/gb10/install-ms-swift.sh   # builds cx-voice-swift from nvcr.io/nvidia/vllm:26.09-py3 + ms-swift@93e0f54, then verifies
```

Pass: capability (12, 1), the `qwen4_moe` template imports, and vLLM generates with Qwen3.5-0.8B. If transformers does not know `qwen4_moe`, upgrade it inside ms-swift's cap (`<5.27`) and re-run, or move `VLLM_BASE` to a newer NGC vLLM release. Record every version and the base digest in `gb10-notes.md`.

## 1. Data (CPU)

`cxv data build --config configs/data/phase-minus-1.yaml` writes `sft/{train,test}.jsonl`, `opsd/voice.jsonl` and `opsd/base.jsonl` in ms-swift format (spec §2). Voice rows carry `teacher_prompt`, built by `build_teacher_prompt(prompt, resources/persona.md)`, and `teacher_id: voice`. Base rows (xLAM tools, policy) have no `teacher_prompt` and set `teacher_id: base`. The paths below use a local copy under `data/work/phase-minus-1/` (gitignored).

## 2. SFT voice LoRA (Qwen3.5-4B, ~200 ABCD conversations)

```bash
swift sft \
  --model Qwen/Qwen3.5-4B --use_hf true --enable_thinking false \
  --tuner_type lora --lora_rank 64 --lora_alpha 128 --target_modules all-linear \
  --dataset data/work/phase-minus-1/sft/train.jsonl --val_dataset data/work/phase-minus-1/sft/test.jsonl \
  --torch_dtype bfloat16 --attn_impl sdpa --loss_scale last_round \
  --max_length 4096 --num_train_epochs 2 --learning_rate 1e-4 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 4 \
  --output_dir $CXV_RUNS_DIR/sft-voice --report_to mlflow
```

Pass: the loss falls, MLflow has the run, peak memory is recorded.

## 3. OPSD, dynamic self-teacher (the shape planned for the 35B target)

```bash
swift rlhf --rlhf_type gkd \
  --model Qwen/Qwen3.5-4B --use_hf true --enable_thinking false --adapters $CXV_RUNS_DIR/sft-voice/<ckpt> \
  --tuner_type lora --lora_rank 64 --lora_alpha 128 --target_modules all-linear \
  --dataset data/work/phase-minus-1/opsd/voice.jsonl \
  --lmbda 1.0 --beta 1.0 --temperature 1.0 --sft_alpha 0 \
  --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.25 --vllm_max_model_len 4352 --sleep_level 1 \
  --max_length 4096 --max_completion_length 256 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 4 --learning_rate 2e-5 \
  --max_steps 100 --save_steps 50 --gradient_checkpointing true \
  --torch_dtype bfloat16 --attn_impl sdpa --report_to mlflow --output_dir $CXV_RUNS_DIR/opsd-voice
```

Check:
- `--adapters` resumes training the voice LoRA, and does not stack a new one on it (confirm in the source or logs);
- the teacher views in the logs contain the persona and the student views do not;
- the per-token divergence histogram: look for the style-token spike that the KL clip targets;
- tool and policy rows: compare dynamic mode against fixed mode (`--teacher_model Qwen/Qwen3.5-4B`, base through `disable_adapter()`, on `opsd/base.jsonl`) on the xLAM eval split.

## 4. Two teachers through servers (4B only)

Serve the voice teacher (base + voice LoRA, merged) and the base teacher with `swift deploy --use_hf true --enable_thinking false --infer_backend vllm --max_logprobs 64` on ports 8000 and 8001 (stop `cx-voice-serve` first; it also uses port 8000). Then, in step 3, use both files (`--dataset data/work/phase-minus-1/opsd/voice.jsonl data/work/phase-minus-1/opsd/base.jsonl`) and add:

```bash
--teacher_model_server '[{"url":"http://127.0.0.1:8000","tags":["voice"]},{"url":"http://127.0.0.1:8001","tags":["base"]}]' \
--teacher_tag_key teacher_id --gkd_logits_topk 64
```

Compare against step 3 on the L1 voice metrics and the tool evals. Note that top-k=64 approximates the full-vocabulary KL.

## 5. Qwen4-35B-A3B readiness (no training yet)

1. Check that the tokenizer loads (`trust_remote_code=True`) and that its vocabulary differs from Qwen3.5's. This confirms the self-teacher decision.
2. Load the model in ms-swift with FP8 or 4-bit weights and LoRA. Record its peak memory, then run 5 OPSD steps with 256-token rollouts. Stop if memory goes above 110 GB (the watchdog floor).
3. Start from ms-swift's own `examples/models/qwen4_moe/fsdp2_sft.sh` (one process, no `NPROC_PER_NODE`). Its PLE-table offload does not save memory on unified memory. If the transformers backend is too slow, try `megatron_sft.sh` and Megatron GKD (`examples/megatron/rlhf/gkd/opsd.sh`).

Record every result in `gb10-notes.md`. A result that contradicts ADR-012 goes back to the architect.
