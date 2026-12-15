"""ms-swift external plugin (``external_plugins: [plugins/single_process_dist.py]``).

ms-swift gap (docs/runbooks/gb10-notes.md): GKD/OPSD with ``use_vllm: true`` and
``vllm_mode: colocate`` run as one plain ``swift rlhf`` process. The colocate vLLM engine is
built with ``distributed_executor_backend='external_launcher'``
(swift/rlhf_trainers/rollout_mixin.py:526), which reads RANK, WORLD_SIZE, MASTER_ADDR, ... from
the environment and dies with ``KeyError: 'RANK'`` in vllm/v1/executor/uniproc_executor.py.
ms-swift fills those in with ``set_default_ddp_config()`` (swift/utils/torch_utils.py:343-352),
but only for GRPO (swift/arguments/rlhf_args.py:345-346).

Fix: call that same function at import. It does nothing when a dist setting already exists, so
torchrun launches are unchanged. ms-swift imports plugins in BaseArguments.__post_init__, before
the trainer builds vLLM, and again in dataloader workers (swift/utils/utils.py:426,477); there
the variables are already set, so the call is a no-op. Remove it once ms-swift does this for
GKD too. Runs only inside the swift image; host code never imports it.
"""

from __future__ import annotations

from swift.utils import set_default_ddp_config

set_default_ddp_config()
