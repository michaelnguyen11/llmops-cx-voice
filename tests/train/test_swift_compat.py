"""The host-side ms-swift pin constant stays in step with the image (task 3.1)."""

from __future__ import annotations

import re

from train_fakes import REPO

from cx_voice.train import swift_compat


def test_pin_matches_the_dockerfile() -> None:
    text = (REPO / "docker/swift.Dockerfile").read_text()
    found = re.search(r"^ARG MS_SWIFT_REF=(\S+)\s*$", text, re.MULTILINE)
    assert found is not None and found.group(1) == swift_compat.MSWIFT_PIN


def test_pinned_commit_is_marked_broken_for_mixed_rows() -> None:
    # Invert or remove this when MSWIFT_PIN is bumped (only after the mixed-rows smoke passes).
    assert swift_compat.MSWIFT_PIN in swift_compat.MIXED_BASE_BROKEN
    assert swift_compat.mixed_base_broken()
