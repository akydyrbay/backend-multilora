"""Training: per-job state and one optimizer step for a set of jobs over one shared forward/backward.

Rules (brief §1.4), all per job:
- steps = ceil(n / batch_size) * epochs; the last step of an epoch takes the remainder; every step is applied;
- example order: shuffled per epoch with the job seed;
- step loss = sum of CE over the step's answer tokens / number of those tokens (micro-batches weighted accordingly);
- AdamW(betas (0.9, 0.999), eps 1e-8, weight decay 0.01), constant lr, grad-norm clipping at 1.0;
- fp16: a dynamic loss scale of its own; on overflow the step is recomputed at half the scale, never skipped.

Split steps: a job's step may be processed in row chunks over several Engine.step calls (the worker fills the room
left in a shared step with part of a big batch job's rows). Gradients accumulate across the chunks exactly as across
micro-batches, every row is weighted by the full step's answer-token count, and the optimizer step is applied once,
when the last row is done. On overflow, or on an error mid-step, the whole step starts again from its first row.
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

MB_OVERHEAD_TOKENS = 512  # fixed cost of one micro-batch in padded-token equivalents (kernel launches, Python, and the
# batched LoRA stacking every job's A/B per module). 128 split steps of varied short rows (tiny) into many micro-batches:
# harness 222ca7d per-step overhead 0.12-0.20 s, tiny 2.08 -> 1.78.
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
        self.chunk_pos, self.chunk_ce = 0, 0.0  # split step: rows of the current step done so far, their CE sum
        self._ntok: tuple[int, int] = (-1, 0)  # (step index, answer tokens of that whole step)

    @property
    def finished(self) -> bool:
        return self.done_steps >= self.total_steps

    @property
    def in_progress(self) -> bool:
        """Part of the current step's rows are done (their gradients are accumulated in p.grad)."""
        return self.chunk_pos > 0

    def current_rows(self) -> list[Encoded]:
        return [self.examples[i] for i in self.plan[self.done_steps]]

    def remaining_rows(self) -> list[Encoded]:
        return self.current_rows()[self.chunk_pos:]

    def step_ntok(self) -> int:
        """Answer tokens of the whole current step: the loss normaliser, also for each chunk of a split step."""
        if self._ntok[0] != self.done_steps:
            self._ntok = (self.done_steps, sum(e.n_targets for e in self.current_rows()))
        return self._ntok[1]

    def restart_step(self) -> None:
        """Drop a partly processed step: it is recomputed from its first row (nothing is skipped)."""
        self.chunk_pos, self.chunk_ce = 0, 0.0
        for p in self.params:
            p.grad = None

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

    def __init__(self, model, ctx, device, micro_tokens: int = 4096, ce_chunk: int = 1024, pad_id: int = 0,
                 mb_overhead: int = MB_OVERHEAD_TOKENS) -> None:
        self.model, self.ctx, self.device = model, ctx, torch.device(device)
        self.micro_tokens, self.ce_chunk, self.pad_id = micro_tokens, ce_chunk, pad_id
        self.mb_overhead = mb_overhead
        self.dtype = next(model.parameters()).dtype

    # ---------------------------------------------------------------- public

    def step(self, jobs: list[JobState], limits: dict[str, int] | None = None) -> None:
        """One optimizer step for every job, or for a job in `limits` only its next `limits[id]` rows (a split step,
        applied when its last row is done). A job whose whole step ran in this call and overflowed is recomputed
        here; a split job that overflows starts its step again in a later call."""
        limits = limits or {}
        pending = [j for j in jobs if not j.finished]
        for j in pending:
            if j.device != self.device:  # offloaded while paused: bring it back
                j.move(self.device)
        split = {j.job_id for j in pending
                 if j.in_progress or limits.get(j.job_id, len(j.remaining_rows())) < len(j.remaining_rows())}
        first = True
        while pending:
            parts = []
            for j in pending:
                if not j.in_progress:
                    for p in j.params:
                        p.grad = None
                lim = limits.get(j.job_id) if first else None
                rows = j.remaining_rows()
                parts.append(rows if lim is None else rows[:max(1, lim)])
            first = False
            try:
                sums = self._forward_backward(pending, parts)
            except BaseException:  # half-accumulated gradients must never be reused: those steps start again
                for j in pending:
                    j.restart_step()
                raise
            complete = []
            for j, rows, ce in zip(pending, parts, sums):
                j.chunk_pos += len(rows)
                j.chunk_ce += ce
                if j.chunk_pos >= len(j.current_rows()):
                    complete.append(j)
            if not complete:
                break
            norms = [j.unscaled_norm() for j in complete]
            finite = torch.isfinite(torch.stack(norms)).tolist()  # one device sync for all jobs
            pending = []
            for j, n, f in zip(complete, norms, finite):
                loss = j.chunk_ce / max(j.step_ntok(), 1)
                applied = j.apply_step(n, f, loss)
                j.restart_step()
                if not applied and j.job_id not in split:
                    pending.append(j)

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
        """Split the step's rows into micro-batches, each padded to its longest row, with rows x longest row <=
        micro_tokens (a single longer row goes alone), minimising padded tokens + mb_overhead per micro-batch.

        Short rows are never padded to a long row's length just because there was room (greedy filling did that: ~40 %
        padding on mixed-length steps). Rows are sorted by length, so an optimal split is a set of runs of that order:
        dynamic programming over the sorted rows. Only the grouping changes; every row's gradient is the same."""
        if not rows:
            return []
        rows = sorted(rows, key=lambda r: -len(r[1].ids))  # stable: equal lengths keep their order
        lens = [len(e.ids) for _, e in rows]
        n, cap, over = len(rows), self.micro_tokens, self.mb_overhead
        best = [0.0] + [math.inf] * n  # best[j]: cost of rows[:j]
        cut = [0] * (n + 1)  # rows[cut[j]:j] is the last micro-batch of that best split
        for j in range(1, n + 1):
            for i in range(j - 1, -1, -1):  # the run rows[i:j] is padded to lens[i], its longest row
                size = j - i
                padded = size * lens[i]
                if size > 1 and padded > cap:
                    break  # a longer run only gets bigger: size grows and lens[i] does not shrink
                cost = best[i] + padded + over
                if cost < best[j]:
                    best[j], cut[j] = cost, i
        mbs, j = [], n
        while j > 0:
            mbs.append(rows[cut[j]:j])
            j = cut[j]
        mbs.reverse()
        return [sorted(mb, key=lambda r: r[0]) for mb in mbs]  # rows contiguous per job

    def _forward_backward(self, jobs: list[JobState], parts: list[list[Encoded]] | None = None) -> list[float]:
        """Accumulate (scaled) gradients for each job's rows in `parts` (default: its remaining rows); every row is
        weighted by loss_scale / answer tokens of the job's whole step. Returns each job's CE sum over those rows."""
        if parts is None:
            parts = [j.remaining_rows() for j in jobs]
        rows = [(k, e) for k, part in enumerate(parts) for e in part]
        weight = [j.loss_scale / max(j.step_ntok(), 1) for j in jobs]
        ce_sum = torch.zeros(len(jobs), dtype=torch.float32, device=self.device)
        for mb in self._micro_batches(rows):
            ce_sum += self._micro_step(mb, jobs, weight)
        return ce_sum.tolist()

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
