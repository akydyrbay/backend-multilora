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
    assert select(p, {}, POLICY)[0] == ["b1", "b2", "b4"]  # b3 does not fit; the smaller b4 does


def test_fast_jobs_always_in_and_budget_shrinks():
    p = pend(job("b1", "batch", 0, 300), job("f1", "fast", 5, 450), job("f2", "fast", 6, 450),
             job("b2", "batch", 1, 30))
    assert select(p, {}, POLICY)[0] == ["f1", "f2"]  # 900 > 500 already: no batch job joins a fast step
    p = pend(job("b1", "batch", 0, 300), job("f1", "fast", 5, 100))
    assert select(p, {}, POLICY)[0] == ["f1", "b1"]


def test_oversized_batch_job_runs_alone():
    p = pend(job("big", "batch", 0, 5000), job("b2", "batch", 1, 100))
    assert select(p, {}, POLICY)[0] == ["big"]


def test_max_jobs():
    p = pend(*[job(f"b{i}", "batch", i, 1) for i in range(10)])
    assert select(p, {}, {**POLICY, "max_jobs": 3})[0] == ["b0", "b1", "b2"]


class FakeState:
    """What select reads from a JobState: the remaining rows of the current step and the step counters."""

    def __init__(self, row_lens, total_steps=10, done_steps=0, chunk_pos=0):
        self.rows = [type("E", (), {"ids": [0] * n})() for n in row_lens]
        self.total_steps, self.done_steps, self.chunk_pos = total_steps, done_steps, chunk_pos

    @property
    def in_progress(self):
        return self.chunk_pos > 0

    def remaining_rows(self):
        return self.rows[self.chunk_pos:]


def test_big_batch_job_takes_leading_rows_that_fit_beside_fast():
    p = pend(job("f1", "fast", 5, 0), job("big", "batch", 0, 0))
    states = {"f1": FakeState([200]), "big": FakeState([150, 100, 100, 100])}
    ids, limits = select(p, states, POLICY)  # fast budget 500: 200 fast + 150 + 100 of big
    assert ids == ["f1", "big"] and limits == {"big": 2}


def test_split_step_in_progress_goes_first_among_batch():
    p = pend(job("b1", "batch", 0, 0), job("b2", "batch", 1, 0))
    p["b1"]["prio"], p["b2"]["prio"] = 1, 2
    states = {"b1": FakeState([600, 600]), "b2": FakeState([300, 300, 300], chunk_pos=1)}
    ids, limits = select(p, states, POLICY)  # b2 resumes its step first (600 left); no 600-token row of b1 fits in 400
    assert ids == ["b2"] and limits == {}


def test_fast_budget_grows_only_with_slack():
    pol = {**POLICY, "fast_budgets": (1000, 2000), "fast_slack": 0.5}
    p = pend(job("f1", "fast", 5, 0), job("big", "batch", 0, 0))
    p["f1"]["deadline"] = 100.0
    step_s = lambda tokens: tokens / 1000  # 2000 tokens = 2 s
    big = [400] * 6
    # 10 steps left; time left 100 s, slack 0.5 -> 50 s: 2000-token steps (20 s total) fit
    ids, limits = select(p, {"f1": FakeState([100], 10), "big": FakeState(big)}, pol, now=0.0, step_s=step_s)
    assert limits == {"big": 4}  # 100 + 4 x 400 <= 2000
    # 40 steps left: 2000 -> 80 s too slow, 1000 -> 40 s fits
    ids, limits = select(p, {"f1": FakeState([100], 40), "big": FakeState(big)}, pol, now=0.0, step_s=step_s)
    assert limits == {"big": 2}  # 100 + 2 x 400 <= 1000
    # 200 steps left: no slack, base fast budget 500
    ids, limits = select(p, {"f1": FakeState([100], 200), "big": FakeState(big)}, pol, now=0.0, step_s=step_s)
    assert limits == {"big": 1}
