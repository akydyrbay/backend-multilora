"""Fused lm_head + cross-entropy over answer positions, chunked, with the gradient computed in the forward pass.

loss = sum_i w_i * CE(h_i @ W^T, t_i). The forward pass computes each chunk's logits once, its CE, and immediately
d loss / d h for that chunk ((softmax - onehot) * w @ W), keeping only that [N, H] gradient. So the [N, vocab]
logits never stay in memory, and there are 2 lm_head matmuls per token instead of 3 with checkpointing.
W (the tied embedding) is frozen: no gradient for it.
"""

from __future__ import annotations

import torch


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, target, tok_w, chunk: int):
        n = h.shape[0]
        ce = torch.empty(n, dtype=torch.float32, device=h.device)
        grad_h = torch.empty_like(h)
        for c in range(0, n, chunk):
            hc, tc, wc = h[c:c + chunk], target[c:c + chunk], tok_w[c:c + chunk]
            logits = (hc @ weight.t()).float()
            lse = torch.logsumexp(logits, dim=-1)
            ce[c:c + chunk] = lse - logits.gather(1, tc[:, None]).squeeze(1)
            p = logits.sub_(lse[:, None]).exp_()  # softmax, in place
            p.scatter_add_(1, tc[:, None], torch.full_like(lse[:, None], -1.0))
            p.mul_(wc[:, None])
            grad_h[c:c + chunk] = (p.to(h.dtype) @ weight).to(h.dtype)
            del logits, p
        ctx.save_for_backward(grad_h)
        ctx.mark_non_differentiable(ce)
        return (ce * tok_w).sum(), ce

    @staticmethod
    def backward(ctx, grad_loss, _grad_ce):
        (grad_h,) = ctx.saved_tensors
        return grad_h * grad_loss.to(grad_h.dtype), None, None, None, None


def linear_ce(h: torch.Tensor, weight: torch.Tensor, target: torch.Tensor, tok_w: torch.Tensor,
              chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (weighted loss sum: differentiable w.r.t. h, per-token CE: detached fp32)."""
    return _LinearCE.apply(h, weight, target, tok_w.float(), chunk)
