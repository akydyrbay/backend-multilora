"""Micro-batch packing: every row exactly once, within the token cap, rows contiguous per job, and minimal
padded tokens + per-micro-batch overhead (checked against brute force). That the grouping leaves gradients unchanged
is covered by test_step_semantics (one big micro-batch == many small ones) and the shared-step parity tests."""

import itertools
import random

import pytest

from service.engine.data import Encoded
from service.engine.step import Engine


def packer(micro_tokens=4096, mb_overhead=128):
    eng = object.__new__(Engine)  # only the packing parameters are needed, no model
    eng.micro_tokens, eng.mb_overhead = micro_tokens, mb_overhead
    return eng


def rows_of(lens_by_job):
    return [(k, Encoded([1] * n, [-100] * n, 0)) for k, lens in enumerate(lens_by_job) for n in lens]


def cost(mbs, over):
    return sum(len(mb) * max(len(e.ids) for _, e in mb) + over for mb in mbs)


def check_valid(rows, mbs, cap):
    assert sorted(id(e) for _, e in rows) == sorted(id(e) for mb in mbs for _, e in mb)  # each row exactly once
    for mb in mbs:
        assert len(mb) == 1 or len(mb) * max(len(e.ids) for _, e in mb) <= cap
        ks = [k for k, _ in mb]
        assert ks == sorted(ks)  # rows contiguous per job (the routed LoRA needs one segment per job)


def brute_force(rows, cap, over):
    """Cheapest split of the length-sorted rows into runs (all 2^(n-1) ways)."""
    srt = sorted(rows, key=lambda r: -len(r[1].ids))
    n, best = len(srt), float("inf")
    for cuts in itertools.product([0, 1], repeat=n - 1):
        mbs, cur = [], [srt[0]]
        for c, r in zip(cuts, srt[1:]):
            if c:
                mbs.append(cur)
                cur = []
            cur.append(r)
        mbs.append(cur)
        if all(len(mb) == 1 or len(mb) * len(mb[0][1].ids) <= cap for mb in mbs):
            best = min(best, cost(mbs, over))
    return best


def test_mixed_lengths_are_not_padded_to_the_longest_row():
    # the bench's "hetero mix": 2 long rows, 4 mid rows, 16 short rows
    rows = rows_of([[1000, 950], [500, 480, 450, 420], [128] * 16])
    mbs = packer()._micro_batches(rows)
    check_valid(rows, mbs, 4096)
    assert sorted(len(mb) for mb in mbs) == [2, 4, 16]
    assert cost(mbs, 0) == 2 * 1000 + 4 * 500 + 16 * 128  # 6048 padded tokens (greedy filling padded ~9000)


def test_full_micro_batch_kept_for_equal_rows_and_oversized_row_alone():
    rows = rows_of([[1024] * 4 + [64]])  # the worker's warm-up step: its 4 x 1024 micro-batch must stay whole
    mbs = packer()._micro_batches(rows)
    assert sorted(len(mb) for mb in mbs) == [1, 4]
    rows = rows_of([[5000, 100, 100]])  # longer than the cap: alone, never dropped
    mbs = packer()._micro_batches(rows)
    check_valid(rows, mbs, 4096)
    assert [len(e.ids) for _, e in min(mbs, key=len)] == [5000]


@pytest.mark.parametrize("seed", range(40))
def test_optimal_and_valid_on_random_steps(seed):
    rng = random.Random(seed)
    cap = rng.choice([256, 512, 1024])
    over = rng.choice([0, 32, 128])
    lens = [[rng.randint(8, 300) for _ in range(rng.randint(1, 4))] for _ in range(rng.randint(1, 4))]
    rows = rows_of(lens)
    if len(rows) > 12:
        rows = rows[:12]
    mbs = packer(cap, over)._micro_batches(rows)
    check_valid(rows, mbs, cap)
    assert cost(mbs, over) == brute_force(rows, cap, over)


def test_empty_step():
    assert packer()._micro_batches([]) == []
