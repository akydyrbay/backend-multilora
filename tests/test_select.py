"""Step composition: all fast jobs, then batch jobs by arrival within the token budget."""

from service.engine.worker import select

POLICY = {"step_tokens": 1000, "step_tokens_fast": 500, "max_jobs": 64}


def job(jid, tier, arrival, tokens):
    return {"id": jid, "tier": tier, "arrival": arrival, "est_step_tokens": tokens}


def pend(*jobs):
    return {j["id"]: j for j in jobs}


def test_batch_only_fills_budget_in_arrival_order():
    p = pend(job("b1", "batch", 1, 400), job("b2", "batch", 2, 400), job("b3", "batch", 3, 400),
             job("b4", "batch", 4, 150))
    assert select(p, {}, POLICY) == ["b1", "b2", "b4"]  # b3 does not fit; the smaller b4 does


def test_fast_jobs_always_in_and_budget_shrinks():
    p = pend(job("b1", "batch", 0, 300), job("f1", "fast", 5, 450), job("f2", "fast", 6, 450),
             job("b2", "batch", 1, 30))
    assert select(p, {}, POLICY) == ["f1", "f2"]  # 900 > 500 already: no batch job joins a fast step
    p = pend(job("b1", "batch", 0, 300), job("f1", "fast", 5, 100))
    assert select(p, {}, POLICY) == ["f1", "b1"]


def test_oversized_batch_job_runs_alone():
    p = pend(job("big", "batch", 0, 5000), job("b2", "batch", 1, 100))
    assert select(p, {}, POLICY) == ["big"]


def test_max_jobs():
    p = pend(*[job(f"b{i}", "batch", i, 1) for i in range(10)])
    assert select(p, {}, {**POLICY, "max_jobs": 3}) == ["b0", "b1", "b2"]
