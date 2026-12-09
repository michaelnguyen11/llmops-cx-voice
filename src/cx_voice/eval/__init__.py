"""Evaluation (M4). Today only the grounded additions of task G.7 (ADR-018).

``grounded_l1`` (deterministic checks), ``grounded_l2`` (Claude judge, absolute scores) and
``grounded_compare`` (plain vs grounded model report) consume a replies file, JSONL
``{"id", "reply"}`` per eval item id, written by generation (``swift infer`` through
``cxv queue``, not here). The generic L1/L2 checks, pairwise L2 and ``cxv gate`` are tasks
4.1-4.4; they can call these modules. Host code: no swift, vllm, trl or unsloth imports.
"""
