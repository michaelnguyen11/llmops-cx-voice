"""CPU tests of the OPSD metrics plugin's torch helpers. Skips without torch (host CI)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "cxv_opsd_metrics.py"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("cxv_opsd_metrics", PLUGIN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_token_kl_matches_definition_and_is_zero_for_equal() -> None:
    m = _load()
    g = torch.Generator().manual_seed(0)
    p = torch.randn(3, 7, generator=g)
    q = torch.randn(3, 7, generator=g)
    ref = torch.nn.functional.kl_div(
        torch.log_softmax(q, -1), torch.log_softmax(p, -1), log_target=True, reduction="none"
    ).sum(-1)
    assert torch.allclose(m.token_kl(p, q), ref, atol=1e-6)
    assert torch.allclose(m.token_kl(p, p), torch.zeros(3), atol=1e-6)
    assert (m.token_kl(p, q) >= 0).all()


def test_swapped_restores_exactly() -> None:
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


class _TinyLM(torch.nn.Module):
    def __init__(self, vocab: int = 11) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, 8)
        self.head = torch.nn.Linear(8, vocab)

    def forward(self, input_ids: Any, use_cache: bool = False) -> Any:
        class Out:
            logits = self.head(self.emb(input_ids))

        return Out()


def test_completion_logits_align_and_kl_zero_against_self() -> None:
    m = _load()
    model = _TinyLM()
    ids = torch.tensor([1, 2, 3, 4, 5])
    logits = m.completion_logits(model, ids, 2)
    full = model(ids[None]).logits[0]
    assert torch.equal(logits, full[2:4])  # predicts tokens 3 and 4 (the completion 4, 5)
    s, k = m.sequence_kl(logits, logits)
    assert k == 2 and abs(s) < 1e-6


def test_no_swift_means_no_callback() -> None:
    m = _load()
    assert m.CALLBACK_NAME == "cxv_opsd_metrics"
    try:
        import swift  # noqa: F401
    except ImportError:
        assert m.OpsdMetricsCallback is None
