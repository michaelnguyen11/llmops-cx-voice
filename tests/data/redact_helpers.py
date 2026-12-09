"""Importable (picklable) analyzer factories for the parallel redaction tests (spawned workers)."""

from __future__ import annotations

import time

from cx_voice.data import redact as R
from cx_voice.data.redact import Span

FOUND = {
    "Anna Lee": R.PERSON,
    "anna.lee@gmail.com": R.EMAIL,
    "212-555-0187": R.PHONE,
    "4111 1111 1111 1111": R.CREDIT_CARD,
    "Berlin": R.LOCATION,
    "10.1.2.3": R.IP,
    "Sarah": R.PERSON,
}


def find_all(text: str, found: dict[str, str]) -> list[Span]:
    out: list[Span] = []
    for value, ent in found.items():
        i = text.find(value)
        while i != -1:
            out.append(Span(ent, i, i + len(value), 0.9))
            i = text.find(value, i + 1)
    return out


def fake_analyzer(text: str) -> list[Span]:
    return find_all(text, FOUND)


def fake_factory() -> R.Analyzer:
    return fake_analyzer


def slow_factory() -> R.Analyzer:
    """An analyzer that takes ~1 s per message: keeps the workers busy while a signal arrives."""

    def analyze(text: str) -> list[Span]:
        time.sleep(1.0)
        return find_all(text, FOUND)

    return analyze


def env_factory() -> R.Analyzer:
    """Fails inside the worker unless the single-thread env vars were set before the build."""
    import os

    for var in R.THREAD_ENV:
        assert os.environ.get(var) == "1", var
    return fake_analyzer


def no_pdeathsig_slow_factory() -> R.Analyzer:
    """Clears PR_SET_PDEATHSIG (as if prctl had failed), then behaves like ``slow_factory``."""
    import ctypes

    ctypes.CDLL(None, use_errno=True).prctl(1, 0, 0, 0, 0)
    return slow_factory()
