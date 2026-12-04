"""Step count and remainder, per-epoch coverage, and micro-batch accumulation == the full-step gradient."""

import math

import torch

from service.engine.data import encode
from service.engine.model import prepare
from service.engine.step import Engine, JobState, TrainSpec, step_plan, total_steps


def test_plan_counts_and_remainder():
    for n, bs, ep in [(11, 4, 1), (11, 4, 2), (32, 8, 1), (33, 16, 2), (5, 1, 1), (7, 16, 1)]:
        plan = step_plan(n, bs, ep, seed=123)
        assert len(plan) == math.ceil(n / bs) * ep == total_steps(n, bs, ep)
        per_epoch = math.ceil(n / bs)
        for e in range(ep):
            chunk = plan[e * per_epoch:(e + 1) * per_epoch]
            assert sorted(i for s in chunk for i in s) == list(range(n))  # every example once per epoch
            assert all(len(s) == bs for s in chunk[:-1]) and len(chunk[-1]) == n - bs * (per_epoch - 1)
    assert step_plan(20, 4, 2, 1) == step_plan(20, 4, 2, 1) != step_plan(20, 4, 2, 2)


def _grads_after_one_step(tok, rows, tiny_factory, micro_tokens):
    model = tiny_factory(0)
    ctx = prepare(model)
    eng = Engine(model, ctx, "cpu", micro_tokens=micro_tokens, ce_chunk=7, pad_id=tok.pad_token_id)
    spec = TrainSpec(r=8, alpha=16, targets=["q_proj", "v_proj", "down_proj"], lr=2e-4, epochs=1, batch_size=8,
                     max_len=128, seed=5)
    job = JobState("j", spec, [encode(r, tok, 128) for r in rows], model, "cpu")
    with torch.no_grad():  # nonzero B so that A also gets a gradient
        for _, b in job.lora.weights.values():
            b.normal_(0, 0.02)
    for p in job.params:
        p.grad = None
    eng._forward_backward([job])
    return [p.grad.clone() / job.loss_scale for p in job.params]


def test_micro_batch_accumulation_equals_full_step(tok, rows, tiny_factory):
    full = _grads_after_one_step(tok, rows, tiny_factory, micro_tokens=1 << 20)
    split = _grads_after_one_step(tok, rows, tiny_factory, micro_tokens=64)
    for a, b in zip(full, split):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-5), (a - b).abs().max()
