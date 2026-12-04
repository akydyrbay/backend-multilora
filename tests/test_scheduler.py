"""Backlog ordering (EDF + Moore-Hodgson), admission control and fast placement, without worker processes."""

import time

from service.cost import JobCost, est_baseline_s, job_cost, micro_split
from service.engine.step import TrainSpec
from service.scheduler import Backend, Item, order_backlog
from service.store import Store

SPEC = TrainSpec(r=16, alpha=32, targets=["q_proj"], lr=1e-4, epochs=1, batch_size=8, max_len=512, seed=0)


def item(store, tier, tokens, step_tokens=1000.0, deadline_after=360.0, arrival_shift=0.0):
    j = store.new_job(tier, total_steps=10, deadline_after_s=deadline_after, est_s=10.0)
    j.arrival += arrival_shift
    j.deadline += arrival_shift
    return Item(j, SPEC, [], JobCost(tokens, 10, step_tokens, 10.0))


def test_moore_hodgson_maximises_jobs_on_time():
    s = Store()
    # all due at t+360; capacity 360 s x 100 tok/s = 36000 tokens: the big job cannot fit with the small ones
    small = [item(s, "batch", 8000, arrival_shift=i * 1e-3) for i in range(4)]
    big = item(s, "batch", 30000, arrival_shift=-1.0)  # arrived first
    now = time.time()
    order = order_backlog([big] + small, now, rate=100.0)
    assert order[-1] is big and set(order[:4]) == set(small)
    # without overload EDF order is kept
    order = order_backlog([big] + small, now, rate=1000.0)
    assert order[0] is big


def test_admission_keeps_steps_within_budget_and_balances_devices():
    store = Store()
    b = Backend(store, ["cpu", "cpu"], policy={"step_tokens": 2500})
    for k in range(6):
        b.submit(*(lambda it: (it.job, it.spec, it.examples, it.cost))(item(store, "batch", 5000, 1000.0,
                                                                          arrival_shift=k * 1e-3)))
    assert [len(a) for a in b.assigned] == [2, 2] and len(b.backlog) == 2  # 2 x 1000 <= 2500 per device
    # a job finishing frees room: the next backlog job is admitted to that device
    done = next(iter(b.assigned[0].values())).job
    b.assigned[0].pop(done.id)
    b._pump()
    assert [len(a) for a in b.assigned] == [2, 2] and len(b.backlog) == 1


def test_fast_jobs_go_to_device_with_least_fast_work():
    store = Store()
    b = Backend(store, ["cpu", "cpu"])
    f1 = item(store, "fast", 9000, deadline_after=60)
    f2 = item(store, "fast", 100, deadline_after=60)
    b.submit(f1.job, f1.spec, f1.examples, f1.cost)
    b.submit(f2.job, f2.spec, f2.examples, f2.cost)
    assert f1.job.gpu != f2.job.gpu and not b.backlog


def test_cost_model():
    assert micro_split(8, 512) == (4, 2) and micro_split(16, 128) == (16, 1) and micro_split(2, 1024) == (2, 1)
    assert micro_split(4, 1024) == (2, 2) and micro_split(3, 1024) == (1, 3)
    c = job_cost([300] * 100, 8, 1, 512)
    assert c.steps == 13 and c.tokens == 30000 and c.step_tokens == 2400
    assert abs(c.est_baseline_s - est_baseline_s(30000, 13, 26)) < 1e-9 and 5 < c.est_baseline_s < 30
