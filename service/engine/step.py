"""Training: per-job state and one optimizer step for a set of jobs over one shared forward/backward.

Rules (brief §1.4), all per job:
- steps = ceil(n / batch_size) * epochs; the last step of an epoch takes the remainder; every step is applied;
- example order: shuffled per epoch with the job seed;
- step loss = sum of CE over the step's answer tokens / number of those tokens (micro-batches weighted accordingly);
- AdamW(betas (0.9, 0.999), eps 1e-8, weight decay 0.01), constant lr, grad-norm clipping at 1.0;
- fp16: a dynamic loss scale of its own; on overflow the step is recomputed at half the scale, never skipped.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import IGNORE, Encoded
from .linear_ce import linear_ce
from .lora import JobLoRA

INIT_SCALE = 2.0**16  # as torch.amp.GradScaler, which the baseline (HF Trainer, fp16 AMP) uses
GROWTH_INTERVAL = 2000
MAX_REDOS = 40


@dataclass
class TrainSpec:
    r: int
    alpha: float
    targets: list[str]
    lr: float
    epochs: int
    batch_size: int
    max_len: int
    seed: int


def step_plan(n: int, batch_size: int, epochs: int, seed: int) -> list[list[int]]:
    """Index lists, one per optimizer step: each epoch a fresh permutation cut into batch_size chunks."""
    rng = random.Random(seed)
    plan = []
    for _ in range(epochs):
        perm = list(range(n))
        rng.shuffle(perm)
        plan += [perm[i:i + batch_size] for i in range(0, n, batch_size)]
    return plan


class JobState:
    def __init__(self, job_id: str, spec: TrainSpec, examples: list[Encoded], model, device) -> None:
        self.job_id, self.spec, self.examples = job_id, spec, examples
        self.device = torch.device(device)
        self.lora = JobLoRA(model, spec.r, spec.alpha, spec.targets, spec.seed, device)
        self.params = self.lora.parameters()
        self.opt = torch.optim.AdamW(self.params, lr=spec.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                                     foreach=True)
        self.plan = step_plan(len(examples), spec.batch_size, spec.epochs, spec.seed)
        self.total_steps = len(self.plan)
        self.done_steps = 0
        self.loss_scale, self.good_steps, self.redos = INIT_SCALE, 0, 0
        self.last_loss: float | None = None

    @property
    def finished(self) -> bool:
        return self.done_steps >= self.total_steps

    def current_rows(self) -> list[Encoded]:
        return [self.examples[i] for i in self.plan[self.done_steps]]

    def nbytes(self) -> int:
        """Device memory this job holds between steps: fp32 weights + AdamW exp_avg and exp_avg_sq."""
        return sum(p.numel() for p in self.params) * 4 * 3

    def move(self, device, copy: bool = False) -> None:
        """Move this paused job's weights, gradients and AdamW state to `device` (offload to CPU RAM / bring back).
        Tensor identity is kept (p.data is reassigned), so the optimizer and the routed LoRA see the moved tensors and
        training resumes exactly. `copy` forces real copies even on the same device (tests)."""
        dev = torch.device(device)
        for p in self.params:
            p.data = p.data.to(dev, copy=copy)
            if p.grad is not None:
                p.grad = p.grad.to(dev, copy=copy)
            st = self.opt.state.get(p)
            for k, v in (st or {}).items():
                if torch.is_tensor(v) and v.dim() > 0:  # exp_avg, exp_avg_sq; the scalar step count stays on CPU
                    st[k] = v.to(dev, copy=copy)
        self.device = dev

    def unscaled_norm(self) -> torch.Tensor:
        """Unscale this job's accumulated gradients in place; return their global L2 norm (a device tensor).
        A step with no answer tokens gets no backward: its gradients are zero (as in a shared micro-batch), so the
        step is still applied (AdamW still decays), alone or shared alike."""
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        grads = [p.grad for p in self.params]
        torch._foreach_mul_(grads, 1.0 / self.loss_scale)
        return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))

    def apply_step(self, norm: torch.Tensor, finite: bool, step_loss: float) -> bool:
        """Clip and apply this job's step. False = overflow (the step is recomputed at half the scale, never skipped)."""
        grads = [p.grad for p in self.params]
        if not finite:
            self.loss_scale /= 2.0
            self.good_steps = 0
            self.redos += 1
            if self.redos <= MAX_REDOS:
                return False
            torch._foreach_zero_(grads)  # NaN that no scale fixes (bad input): never fail the job
            norm = torch.zeros((), device=norm.device)
        torch._foreach_mul_(grads, torch.clamp(1.0 / (norm + 1e-6), max=1.0))  # == clip_grad_norm_(max_norm=1.0)
        self.opt.step()
        for p in self.params:  # a paused job keeps no gradients (the next step starts from None anyway)
            p.grad = None
        self.done_steps += 1
        self.redos = 0
        self.last_loss = step_loss
        self.good_steps += 1
        if self.good_steps >= GROWTH_INTERVAL:
            self.loss_scale *= 2.0
            self.good_steps = 0
        return True


class Engine:
    """One frozen base on one device; trains any set of jobs, one optimizer step each per call to step()."""

    def __init__(self, model, ctx, device, micro_tokens: int = 4096, ce_chunk: int = 1024, pad_id: int = 0) -> None:
        self.model, self.ctx, self.device = model, ctx, torch.device(device)
        self.micro_tokens, self.ce_chunk, self.pad_id = micro_tokens, ce_chunk, pad_id
        self.dtype = next(model.parameters()).dtype

    # ---------------------------------------------------------------- public

    def step(self, jobs: list[JobState]) -> None:
        pending = [j for j in jobs if not j.finished]
        for j in pending:
            if j.device != self.device:  # offloaded while paused: bring it back
                j.move(self.device)
        while pending:
            for j in pending:
                for p in j.params:
                    p.grad = None
            ce = self._forward_backward(pending)
            norms = [j.unscaled_norm() for j in pending]
            finite = torch.isfinite(torch.stack(norms)).tolist()  # one device sync for all jobs
            pending = [j for j, n, f in zip(pending, norms, finite) if not j.apply_step(n, f, ce[j.job_id])]

    @torch.no_grad()
    def eval_loss(self, lora: JobLoRA, examples: list[Encoded]) -> float:
        """Mean CE per answer token with this adapter (tests and diagnostics; no gradients)."""
        tot, cnt = 0.0, 0
        for e in examples:
            ids = torch.tensor([e.ids], device=self.device)
            self.ctx.set([(0, 1, lora)], None)
            try:
                hidden = self.model.model(input_ids=ids).last_hidden_state
            finally:
                self.ctx.clear()
            t = torch.tensor(e.labels[1:], device=self.device)
            m = t != IGNORE
            if m.any():
                tot += float(F.cross_entropy(self.model.lm_head(hidden[0, :-1][m]).float(), t[m], reduction="sum"))
                cnt += int(m.sum())
        return tot / max(cnt, 1)

    # ---------------------------------------------------------------- internals

    def _micro_batches(self, rows: list[tuple[int, Encoded]]) -> list[list[tuple[int, Encoded]]]:
        """Greedy by length (longest first): rows x padded length <= micro_tokens; a single longer row goes alone."""
        rows = sorted(rows, key=lambda r: -len(r[1].ids))
        mbs, cur = [], []
        for r in rows:
            if cur and (len(cur) + 1) * len(cur[0][1].ids) > self.micro_tokens:
                mbs.append(cur)
                cur = []
            cur.append(r)
        if cur:
            mbs.append(cur)
        return [sorted(mb, key=lambda r: r[0]) for mb in mbs]  # rows contiguous per job

    def _forward_backward(self, jobs: list[JobState]) -> dict[str, float]:
        rows, ntok = [], []
        for k, j in enumerate(jobs):
            step_rows = j.current_rows()
            ntok.append(sum(e.n_targets for e in step_rows))
            rows += [(k, e) for e in step_rows]
        weight = [j.loss_scale / max(n, 1) for j, n in zip(jobs, ntok)]
        ce_sum = torch.zeros(len(jobs), dtype=torch.float32, device=self.device)
        for mb in self._micro_batches(rows):
            ce_sum += self._micro_step(mb, jobs, weight)
        sums = ce_sum.tolist()
        return {j.job_id: sums[k] / max(ntok[k], 1) for k, j in enumerate(jobs)}

    def _micro_step(self, mb, jobs: list[JobState], weight: list[float]) -> torch.Tensor:
        dev, B = self.device, len(mb)
        L = max(len(e.ids) for _, e in mb)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.long)
        lab = torch.full((B, L), IGNORE, dtype=torch.long)
        segs, start = [], 0
        for b, (k, e) in enumerate(mb):
            n = len(e.ids)
            ids[b, :n] = torch.tensor(e.ids)
            att[b, :n] = 1
            lab[b, :n] = torch.tensor(e.labels)
            if b + 1 == B or mb[b + 1][0] != k:
                segs.append((start, b + 1, jobs[k].lora))
                start = b + 1
        seg_of_row = []
        for i, (s0, e0, _) in enumerate(segs):
            seg_of_row += [i] * (e0 - s0)
        row_job = torch.tensor([k for k, _ in mb], device=dev)
        row_w = torch.tensor([weight[k] for k, _ in mb], dtype=torch.float32, device=dev)
        ids, att, lab = ids.to(dev, non_blocking=True), att.to(dev, non_blocking=True), lab.to(dev, non_blocking=True)

        self.ctx.set(segs, torch.tensor(seg_of_row, device=dev))
        try:
            hidden = self.model.model(input_ids=ids, attention_mask=att).last_hidden_state
        finally:
            self.ctx.clear()
        tgt = lab[:, 1:]
        mask = tgt != IGNORE
        h = hidden[:, :-1][mask]  # answer positions only: never a [B, L, vocab] tensor
        ce_sum = torch.zeros(len(jobs), dtype=torch.float32, device=dev)
        if h.shape[0] == 0:
            return ce_sum
        t = tgt[mask]
        tok_job = row_job[:, None].expand_as(tgt)[mask]
        tok_w = row_w[:, None].expand_as(tgt)[mask]
        loss, ce = linear_ce(h, self.model.lm_head.weight, t, tok_w, self.ce_chunk)
        ce_sum.index_add_(0, tok_job, ce)
        loss.backward()
        return ce_sum


def total_steps(n: int, batch_size: int, epochs: int) -> int:
    return math.ceil(n / batch_size) * epochs
