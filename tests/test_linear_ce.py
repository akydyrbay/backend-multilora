"""Fused lm_head + CE == autograd over F.cross_entropy (loss, per-token CE and dL/dh), across chunk boundaries."""

import pytest
import torch
import torch.nn.functional as F

from service.engine.linear_ce import linear_ce


@pytest.mark.parametrize("n,chunk", [(1, 4), (7, 3), (16, 16), (33, 8)])
def test_matches_autograd(n, chunk):
    g = torch.Generator().manual_seed(n)
    V, H = 97, 24
    w = torch.randn(V, H, generator=g, dtype=torch.float64)
    h0 = torch.randn(n, H, generator=g, dtype=torch.float64)
    t = torch.randint(0, V, (n,), generator=g)
    tw = torch.rand(n, generator=g, dtype=torch.float64) * 50

    h1 = h0.clone().requires_grad_()
    ref_ce = F.cross_entropy(h1 @ w.t(), t, reduction="none")
    (ref_ce * tw).sum().backward()

    h2 = h0.clone().requires_grad_()
    loss, ce = linear_ce(h2, w, t, tw.double(), chunk)
    (loss * 3.0).backward()  # an upstream gradient scales dL/dh
    assert torch.allclose(ce.double(), ref_ce.detach(), atol=1e-5)
    assert torch.allclose(loss.double(), (ref_ce * tw).sum().detach(), rtol=1e-5)
    assert torch.allclose(h2.grad, 3.0 * h1.grad, rtol=1e-4, atol=1e-4)  # logits are computed in fp32 by design
