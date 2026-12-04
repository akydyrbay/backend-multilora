"""Cost model.

est_baseline_s: the baseline's training time for a job (the harness sets fast deadlines at max(60 s, 3 x that)).
Least-squares fit of reference.json's t_train_s on the open-seed jobs (186 jobs, median relative error 9.5 %),
with the baseline's own micro-batching (largest divisor mb of batch_size with mb * max_len <= 2048):
    t = 0.674 + 0.000369 * tokens - 0.1466 * steps + 0.3593 * micro_batches
where tokens = sum of row lengths x epochs, steps = ceil(n / bs) x epochs, micro_batches = steps x (bs / mb).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BATCH_WINDOW_S = 360.0
FAST_MIN_S, FAST_X = 60.0, 3.0
REF_MICRO_TOKENS = 2048


def micro_split(bs: int, max_len: int) -> tuple[int, int]:
    mb = max([b for b in range(1, bs + 1) if bs % b == 0 and b * max_len <= REF_MICRO_TOKENS] or [1])
    return mb, bs // mb


def est_baseline_s(tokens: int, steps: int, micro_batches: int) -> float:
    return max(1.0, 0.674 + 0.000369 * tokens - 0.1466 * steps + 0.3593 * micro_batches)


def deadline_after_s(tier: str, est_s: float) -> float:
    return max(FAST_MIN_S, FAST_X * est_s) if tier == "fast" else BATCH_WINDOW_S


@dataclass
class JobCost:
    tokens: int  # trained tokens over all epochs
    steps: int
    step_tokens: float  # tokens of an average step (the job's share of a shared step)
    est_baseline_s: float


def job_cost(row_lens: list[int], batch_size: int, epochs: int, max_len: int) -> JobCost:
    n = max(len(row_lens), 1)
    steps = math.ceil(n / batch_size) * epochs
    tokens = sum(row_lens) * epochs
    mb, gas = micro_split(batch_size, max_len)
    return JobCost(tokens, steps, sum(row_lens) / n * min(batch_size, n), est_baseline_s(tokens, steps, steps * gas))
