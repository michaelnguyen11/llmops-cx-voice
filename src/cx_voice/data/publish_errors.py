"""Publish refusals shared by the publish and grounded-publish modules."""

from __future__ import annotations


class PublishRefused(RuntimeError):
    """A precondition failed (CLI exit 3). Nothing was pushed."""


class EvalFrozenError(PublishRefused):
    """``eval-vE`` / ``eval-grounded-vE`` exists on the Hub with a different ``sha256``
    (spec 2.4, ADR-015)."""
