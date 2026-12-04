"""Shared steps: a job trained beside others == the same job trained alone (CPU fp32, tiny Qwen3).

Covers jobs with different ranks, targets, batch sizes, lengths and step counts, jobs at different step indices,
a garbage neighbour, an fp16-style overflow in one job (only that job is redone), and a job with no answer tokens.
The multi-job tests run through both LoRA paths: the batched gather-bmm and the per-job loop.
"""

import random

import pytest
import torch

from service.engine import lora as lora_mod
from service.engine.data import encode
from service.engine.model import prepare
from service.engine.step import Engine, JobState, TrainSpec

TOL = 1e-5


def rows_for(k, n, long=False):
    rng = random.Random(k)
    words = "alpha beta gamma delta river stone light cloud seven quiet orange window".split()
    out = []
    for i in range(n):
        ln = rng.randint(3, 40 if long else 12)
        row = {"instruction": f"Task {k}-{i}: " + " ".join(rng.choices(words, k=rng.randint(2, 8))),
               "output": " ".join(rng.choices(words, k=ln))}
        if i % 3 == 0:
            row["input"] = " ".join(rng.choices(words, k=rng.randint(1, 10)))
        out.append(row)
    return out


SPECS = {
    "A": TrainSpec(r=8, alpha=16, targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                   lr=2e-4, epochs=1, batch_size=4, max_len=96, seed=11),
    "B": TrainSpec(r=4, alpha=8, targets=["q_proj", "v_proj"], lr=1e-4, epochs=2, batch_size=3, max_len=64, seed=22),
    "C": TrainSpec(r=16, alpha=32, targets=["q_proj", "k_proj", "v_proj", "o_proj"], lr=2e-4, epochs=1, batch_size=1,
                   max_len=128, seed=33),
}
ROWS = {"A": rows_for(1, 10), "B": rows_for(2, 7), "C": rows_for(3, 5, long=True)}


@pytest.fixture(scope="module")
def setup(tok):
    from tests.conftest import make_tiny

    model = make_tiny(0)
    eng = Engine(model, prepare(model), "cpu", micro_tokens=160, ce_chunk=32, pad_id=tok.pad_token_id)
    enc = {k: [encode(r, tok, SPECS[k].max_len) for r in ROWS[k]] for k in SPECS}
    return model, eng, enc


@pytest.fixture(params=["gather", "loop"])
def lora_path(request, monkeypatch):
    monkeypatch.setattr(lora_mod, "GATHER_BYTES", 2**62 if request.param == "gather" else -1)
    return request.param


def new_job(setup, k, rows=None):
    model, _, enc = setup
    return JobState(k, SPECS[k], rows if rows is not None else enc[k], model, "cpu")


def train_alone(setup, k):
    j = new_job(setup, k)
    while not j.finished:
        setup[1].step([j])
    return j


def assert_same(a: JobState, b: JobState, tol=TOL):
    assert a.done_steps == b.done_steps == a.total_steps
    worst = max(float((p - q).abs().max()) for p, q in zip(a.params, b.params))
    assert worst < tol, f"{a.job_id}: max param diff {worst}"
    assert abs(a.last_loss - b.last_loss) < 1e-5


def test_shared_equals_alone(setup, lora_path):
    alone = {k: train_alone(setup, k) for k in SPECS}
    shared = {k: new_job(setup, k) for k in SPECS}
    eng = setup[1]
    while not all(j.finished for j in shared.values()):
        eng.step([j for j in shared.values() if not j.finished])  # finished jobs drop out, the rest keep sharing
    for k in SPECS:
        assert_same(shared[k], alone[k])


def test_jobs_at_different_step_indices(setup, lora_path):
    alone = {k: train_alone(setup, k) for k in ("A", "B")}
    a, b = new_job(setup, "A"), new_job(setup, "B")
    eng = setup[1]
    for _ in range(2):  # A starts two steps ahead, then they share
        eng.step([a])
    while not (a.finished and b.finished):
        eng.step([j for j in (a, b) if not j.finished])
    assert_same(a, alone["A"])
    assert_same(b, alone["B"])


def test_garbage_neighbour_does_not_change_job(setup, tok, lora_path):
    rng = random.Random(5)
    model, eng, enc = setup
    garbage = []
    for e in enc["C"]:
        ids = [rng.randrange(1000, 150000) for _ in e.ids]
        garbage.append(type(e)(ids, [x if lab != -100 else -100 for x, lab in zip(ids, e.labels)], e.n_targets))
    p1, q1 = new_job(setup, "A"), new_job(setup, "C")
    p2, q2 = new_job(setup, "A"), new_job(setup, "C", rows=garbage)
    for p, q in ((p1, q1), (p2, q2)):
        while not p.finished:
            eng.step([j for j in (p, q) if not j.finished])
    assert_same(p1, p2, tol=1e-6)


def test_overflow_in_one_job_redoes_only_that_job(setup, lora_path):
    alone = train_alone(setup, "A")
    p, q = new_job(setup, "A"), new_job(setup, "B")
    q.loss_scale = 1e38  # Q's scaled gradients overflow: Q is recomputed at lower scales, P is applied once
    eng = setup[1]
    calls = {"n": 0}
    orig = eng._forward_backward

    def counting(jobs, *args):
        calls["n"] += 1
        if calls["n"] > 1:
            assert [j.job_id for j in jobs] == ["B"], "a redo pass must contain only the overflowed job"
        return orig(jobs, *args)

    eng._forward_backward = counting
    try:
        eng.step([p, q])
    finally:
        eng._forward_backward = orig
    assert calls["n"] > 1 and q.done_steps == 1 and q.loss_scale < 1e38
    while not p.finished:
        eng.step([j for j in (p, q) if not j.finished])
    assert_same(p, alone)


def test_step_without_answer_tokens_is_applied(setup, lora_path):
    """Rows whose answers were cut away (no answer tokens): every step is still applied (zero gradients, so only
    AdamW's weight decay moves the weights), never an error, and alone == shared."""
    _, eng, enc = setup
    empty = [type(e)(e.ids, [-100] * len(e.labels), 0) for e in enc["B"]]
    z_alone = new_job(setup, "B", rows=empty)
    before = [p.detach().clone() for p in z_alone.params]
    while not z_alone.finished:
        eng.step([z_alone])
    assert z_alone.done_steps == z_alone.total_steps and z_alone.last_loss == 0.0
    assert max(float((p - q).abs().max()) for p, q in zip(z_alone.params, before)) > 0  # decay applied
    z, a = new_job(setup, "B", rows=empty), new_job(setup, "A")
    while not (z.finished and a.finished):
        eng.step([j for j in (z, a) if not j.finished])
    assert_same(z, z_alone)
    assert_same(a, train_alone(setup, "A"))


def test_offload_and_restore_between_steps_changes_nothing(setup, lora_path):
    """A paused job moved out (real copies of weights and AdamW state) and back between steps trains exactly as one
    that stayed in place; a shared neighbour is unaffected. Engine.step brings a moved job back by itself."""
    alone_a, alone_b = train_alone(setup, "A"), train_alone(setup, "B")
    eng = setup[1]
    a, b = new_job(setup, "A"), new_job(setup, "B")
    n = 0
    while not (a.finished and b.finished):
        eng.step([j for j in (a, b) if not j.finished])
        n += 1
        if not a.finished:
            ids = [id(p) for p in a.params]
            a.move("cpu", copy=True)  # new storage for every tensor, same Parameter objects
            assert [id(p) for p in a.params] == ids and all(p.grad is None for p in a.params)
            if n % 2:
                a.device = torch.device("meta")  # pretend it is elsewhere: the next step must move it back
    assert_same(a, alone_a)
    assert_same(b, alone_b)


def train_split(eng, jobs, limit_of):
    """Train jobs together; job k's steps are processed in chunks of limit_of[k] rows (None = whole steps)."""
    while not all(j.finished for j in jobs):
        live = [j for j in jobs if not j.finished]
        eng.step(live, {j.job_id: limit_of[j.job_id] for j in live if limit_of.get(j.job_id)})


@pytest.mark.parametrize("chunk", [1, 2])
def test_split_steps_equal_whole_steps(setup, lora_path, chunk):
    """A step processed in row chunks over several calls == the same step processed at once (alone and shared)."""
    eng = setup[1]
    alone_a, alone_b = train_alone(setup, "A"), train_alone(setup, "B")
    a = new_job(setup, "A")
    train_split(eng, [a], {"A": chunk})
    assert_same(a, alone_a)
    a, b = new_job(setup, "A"), new_job(setup, "B")
    train_split(eng, [a, b], {"A": chunk})  # A split, its neighbour B whole
    assert_same(a, alone_a)
    assert_same(b, alone_b)


def test_split_step_applies_only_after_its_last_row(setup):
    eng = setup[1]
    a = new_job(setup, "A")  # batch_size 4
    before = [p.detach().clone() for p in a.params]
    eng.step([a], {"A": 1})
    assert a.done_steps == 0 and a.chunk_pos == 1 and a.in_progress
    assert all(torch.equal(p, q) for p, q in zip(a.params, before))  # nothing applied yet
    eng.step([a], {"A": 2})
    assert a.done_steps == 0 and a.chunk_pos == 3
    eng.step([a], {"A": 5})  # more than remain: the step completes
    assert a.done_steps == 1 and a.chunk_pos == 0 and not a.in_progress


def test_overflow_in_split_step_restarts_that_step_later(setup, lora_path):
    """A split job that overflows on its last chunk is not redone in the same call (that would run its whole step
    beside fast jobs): the step restarts from its first row next time. Nothing is skipped; the neighbour is unaffected.
    (A limit that covers all remaining rows of a fresh step is a whole step, redone in the same call as before.)"""
    eng = setup[1]
    alone_a = train_alone(setup, "A")
    a, b = new_job(setup, "A"), new_job(setup, "B")
    b.loss_scale = 1e38
    calls = {"n": 0}
    orig = eng._forward_backward

    def counting(jobs, *args):
        calls["n"] += 1
        return orig(jobs, *args)

    eng._forward_backward = counting
    try:
        while b.done_steps == 0:
            for _ in range(2):  # B's step (3 rows) as 2 rows, then the last row: the second call completes it
                calls["n"] = 0
                eng.step([a, b], {"B": 2})
                assert calls["n"] == 1, "a split job's overflow must not trigger a redo pass in the same call"
                if b.done_steps:
                    break
    finally:
        eng._forward_backward = orig
    assert b.loss_scale < 1e38 and b.chunk_pos == 0
    train_split(eng, [a, b], {"B": 2})
    assert_same(a, alone_a)
    assert b.done_steps == b.total_steps


def test_error_mid_step_restarts_split_steps(setup, lora_path):
    """An error during a call (e.g. CUDA OOM) must not leave half-accumulated gradients behind: every job of that call
    restarts its step from the first row, and training then ends exactly as without the error."""
    eng = setup[1]
    alone_a, alone_b = train_alone(setup, "A"), train_alone(setup, "B")
    a, b = new_job(setup, "A"), new_job(setup, "B")
    eng.step([a, b], {"A": 2})
    assert a.in_progress
    orig, state = eng._micro_step, {"n": 0}

    def flaky(*args):
        state["n"] += 1
        if state["n"] == 1:
            orig(*args)  # gradients of the first micro-batch are accumulated, then the call fails
            raise RuntimeError("injected")
        return orig(*args)

    eng._micro_step = flaky
    try:
        with pytest.raises(RuntimeError):
            eng.step([a, b], {"A": 1})
    finally:
        eng._micro_step = orig
    assert not a.in_progress and all(p.grad is None for p in a.params)
    train_split(eng, [a, b], {"A": 2})
    assert_same(a, alone_a)
    assert_same(b, alone_b)
