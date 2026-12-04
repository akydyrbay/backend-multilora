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
from torch.utils.checkpoint import checkpoint

from .data import IGNORE, Encoded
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

    def apply_step(self, step_loss: float) -> bool:
        """Unscale, check, clip and apply this job's accumulated gradients. False = overflow, redo the step."""
        grads = [p.grad for p in self.params]
        torch._foreach_mul_(grads, 1.0 / self.loss_scale)
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        if not bool(torch.isfinite(norm)):
            self.loss_scale /= 2.0
            self.good_steps = 0
            self.redos += 1
            if self.redos <= MAX_REDOS:
                return False
            torch._foreach_zero_(grads)  # NaN that no scale fixes (bad input): never fail the job
            norm = torch.zeros((), device=norm.device)
        torch._foreach_mul_(grads, torch.clamp(1.0 / (norm + 1e-6), max=1.0))  # == clip_grad_norm_(max_norm=1.0)
        self.opt.step()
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

    def __init__(self, model, ctx, device, micro_tokens: int = 4096, ce_chunk: int = 2048, pad_id: int = 0) -> None:
        self.model, self.ctx, self.device = model, ctx, torch.device(device)
        self.micro_tokens, self.ce_chunk, self.pad_id = micro_tokens, ce_chunk, pad_id
        self.dtype = next(model.parameters()).dtype

    # ---------------------------------------------------------------- public

    def step(self, jobs: list[JobState]) -> None:
        pending = [j for j in jobs if not j.finished]
        while pending:
            for j in pending:
                for p in j.params:
                    p.grad = None
            ce = self._forward_backward(pending)
            pending = [j for j in pending if not j.apply_step(ce[j.job_id])]

    @torch.no_grad()
    def eval_loss(self, lora: JobLoRA, examples: list[Encoded]) -> float:
        """Mean CE per answer token with this adapter (tests and diagnostics; no gradients)."""
        tot, cnt = 0.0, 0
        for e in examples:
            ids = torch.tensor([e.ids], device=self.device)
            self.ctx.segments = [(0, 1, lora)]
            try:
                hidden = self.model.model(input_ids=ids).last_hidden_state
            finally:
                self.ctx.segments = []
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
        return {j.job_id: float(ce_sum[k]) / max(ntok[k], 1) for k, j in enumerate(jobs)}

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
        row_job = torch.tensor([k for k, _ in mb], device=dev)
        row_w = torch.tensor([weight[k] for k, _ in mb], dtype=torch.float32, device=dev)
        ids, att, lab = ids.to(dev, non_blocking=True), att.to(dev, non_blocking=True), lab.to(dev, non_blocking=True)

        self.ctx.segments = segs
        try:
            hidden = self.model.model(input_ids=ids, attention_mask=att).last_hidden_state
        finally:
            self.ctx.segments = []
        tgt = lab[:, 1:]
        mask = tgt != IGNORE
        h = hidden[:, :-1][mask]  # answer positions only: never a [B, L, vocab] tensor
        t = tgt[mask]
        tok_job = row_job[:, None].expand_as(tgt)[mask]
        tok_w = row_w[:, None].expand_as(tgt)[mask]

        lm_head = self.model.lm_head
        loss = hidden.new_zeros((), dtype=torch.float32)
        ce_sum = torch.zeros(len(jobs), dtype=torch.float32, device=dev)
        for c in range(0, h.shape[0], self.ce_chunk):
            ce = checkpoint(_token_ce, lm_head, h[c:c + self.ce_chunk], t[c:c + self.ce_chunk], use_reentrant=False)
            loss = loss + (ce * tok_w[c:c + self.ce_chunk]).sum()
            ce_sum.index_add_(0, tok_job[c:c + self.ce_chunk], ce.detach())
        if h.shape[0]:
            loss.backward()
        return ce_sum


def _token_ce(lm_head, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(lm_head(h).float(), t, reduction="none")


def total_steps(n: int, batch_size: int, epochs: int) -> int:
    return math.ceil(n / batch_size) * epochs
