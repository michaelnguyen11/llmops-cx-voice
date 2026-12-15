"""Host-readable facts about the pinned ms-swift (task 3.1; FR-T1).

``MSWIFT_PIN`` mirrors ``ARG MS_SWIFT_REF`` in ``docker/swift.Dockerfile``
(``tests/train/test_swift_compat.py`` fails if they drift). Host code never imports ``swift``.
"""

from __future__ import annotations

MSWIFT_PIN = "93e0f54f4866bc09569d69e2901989f675ffce25"

# ms-swift commits where a GKD micro-batch mixing ``teacher_prompt`` voice rows with base rows
# crashes: it encodes a teacher view for every row (``swift/rlhf_trainers/gkd_helpers.py:65-76``),
# base rows have ``teacher_messages=None`` (``swift/rl_core/data.py:97-98,117``) and
# ``swift/rlhf_trainers/utils.py:903`` raises "'NoneType' object is not reversible".
# ``cxv train run`` refuses a plain OPSD run with ``opsd/base.jsonl`` while ``MSWIFT_PIN`` is in
# this set. The set holds the literal hash, so changing ``MSWIFT_PIN`` lifts the refusal by itself.
# Bump the pin only after ``tests/test_smoke_opsd.py::test_opsd_smoke_mixed_rows`` passes on the
# new commit (it is an expected-failure test that fails if it starts passing). In the same PR
# invert or remove ``test_pinned_commit_is_marked_broken_for_mixed_rows``.
MIXED_BASE_BROKEN: frozenset[str] = frozenset({"93e0f54f4866bc09569d69e2901989f675ffce25"})


def mixed_base_broken() -> bool:
    """True if the pinned ms-swift crashes on micro-batches that mix voice and base rows."""
    return MSWIFT_PIN in MIXED_BASE_BROKEN
