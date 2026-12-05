"""One training process per device. Receives jobs, picks the jobs of each shared step, trains, exports adapters.

Messages in:  ("add", payload)           payload: {id, tier, arrival, spec: dict, examples: [Encoded], tar_path}
Messages out: ("ready", idx, info) | ("progress", id, done_steps, loss) | ("done", id, done_steps, loss, done_at)
              | ("stats", idx, dict) | ("log", idx, text)
"""

from __future__ import annotations

import importlib
import os
import queue
import time
import traceback

MAX_JOB_ERRORS = 3
# Paused jobs' weights + AdamW state (an r 64 all-linear job holds ~0.5 GB) move to CPU RAM when allocated GPU memory
# between steps passes a limit: device total - the warm-up step's activation peak - this margin. SOUP_OFFLOAD_GB sets
# the limit directly. They come back when picked again. The margin also covers the batched LoRA's per-row copies, which
# the single-job warm-up does not use (up to ~1 GB more in a step of many short r 64 rows).
OFFLOAD_MARGIN_GB = 2.0
REGROW_STEPS = 100  # clean steps after an OOM before micro_tokens is doubled back towards its configured value


def build_model(model_factory: str, device: str):
    import torch

    from .model import load_base, prepare

    if model_factory == "hf":
        return load_base(device)
    mod, fn = model_factory.split(":")
    model = getattr(importlib.import_module(mod), fn)().to(torch.device(device))
    return model, prepare(model)


DEFAULT_POLICY = {"step_tokens": 4096, "step_tokens_fast": 2048, "max_jobs": 64,
                  "fast_budgets": (4096, 6144),  # larger fast-step budgets, used while every fast job has slack
                  "fast_slack": 0.7}  # a fast job's remaining steps must fit in this share of its time left


def _rows_tokens(rows) -> int:
    return sum(len(e.ids) for e in rows)


def fast_budget(fast: list[dict], states: dict, policy: dict, now: float | None, step_s) -> int:
    """Token budget of a step with fast jobs: the largest of policy["fast_budgets"] at which every fast job, if all its
    remaining steps were that big, still finishes within fast_slack of its time left; else step_tokens_fast."""
    base = policy["step_tokens_fast"]
    if now is None or step_s is None:
        return base
    for b in sorted(policy.get("fast_budgets", ()), reverse=True):
        if b <= base:
            break
        ok = True
        for p in fast:
            st = states.get(p["id"])
            left = (st.total_steps - st.done_steps) if st is not None else p.get("total_steps", 1)
            if left * step_s(b) > policy.get("fast_slack", 0.7) * (p.get("deadline", now) - now):
                ok = False
                break
        if ok:
            return b
    return base


def select(pending: dict, states: dict, policy: dict, now: float | None = None,
           step_s=None) -> tuple[list[str], dict[str, int]]:
    """The jobs of the next shared step, and for split jobs how many of their step's remaining rows to process.

    Every fast job is in it (earliest deadline first). Then batch jobs (a split step in progress first, then the
    backend's priority order) join while the step's tokens (each job's remaining current-step rows) stay within the
    budget. A batch job that does not fit whole takes the leading rows of its step that do fit (a split step,
    applied when all its rows are done), so big batch jobs keep moving beside fast jobs and steps stay full. The budget
    is smaller while a fast job is in the step (fast_budget). A batch job bigger than the budget runs whole when the
    step is otherwise empty."""
    def rows(p):
        st = states.get(p["id"])
        return st.remaining_rows() if st is not None else None

    def key(p):
        st = states.get(p["id"])
        if p["tier"] == "fast":
            return (0, 0, p.get("deadline", 0), p["arrival"])
        return (1, 0 if st is not None and st.in_progress else 1, p.get("prio", 0), p["arrival"])

    order = sorted(pending.values(), key=key)
    fast = [p for p in order if p["tier"] == "fast"]
    budget = fast_budget(fast, states, policy, now, step_s) if fast else policy["step_tokens"]
    chosen, limits, used = [], {}, 0
    for p in order:
        if len(chosen) >= policy["max_jobs"]:
            break
        r = rows(p)
        t = _rows_tokens(r) if r is not None else p["est_step_tokens"]
        if p["tier"] == "fast" or not chosen or used + t <= budget:
            chosen.append(p["id"])
            used += t
            continue
        if r is None:
            continue
        n, acc = 0, 0
        for e in r:  # the leading rows that still fit
            if used + acc + len(e.ids) > budget:
                break
            acc += len(e.ids)
            n += 1
        if n:
            chosen.append(p["id"])
            limits[p["id"]] = n
            used += acc
    return chosen, limits


class StepTimer:
    """Step wall time as a function of its tokens, a + b * tokens, least squares over the measured steps."""

    def __init__(self, a: float = 0.25, b: float = 1 / 1500) -> None:
        self.a0, self.b0 = a, b
        self.n = self.sx = self.sy = self.sxx = self.sxy = 0.0

    def add(self, tokens: int, seconds: float) -> None:
        self.n += 1
        self.sx += tokens
        self.sy += seconds
        self.sxx += tokens * tokens
        self.sxy += tokens * seconds

    def coef(self) -> tuple[float, float]:
        den = self.n * self.sxx - self.sx * self.sx
        if self.n < 20 or den <= 0:
            return self.a0, self.b0
        b = (self.n * self.sxy - self.sx * self.sy) / den
        a = (self.sy - b * self.sx) / self.n
        if b <= 0:
            return self.a0, self.b0
        return min(max(a, 0.0), 2.0), b

    def __call__(self, tokens: int) -> float:
        a, b = self.coef()
        return a + b * tokens


def _warmup(eng, model, device: str) -> float:
    """One synthetic job with the largest shapes (r 64, all targets, a full micro-batch of max-length rows) so kernels
    and allocator are hot and the peak memory is known before readiness. On OOM, micro_tokens is halved and retried."""
    import torch

    t0 = time.time()
    while True:
        try:
            _warmup_step(eng, model, device)
            return time.time() - t0
        except torch.OutOfMemoryError:
            if eng.micro_tokens <= 256:
                raise
            torch.cuda.empty_cache()
            eng.micro_tokens //= 2


def _warmup_step(eng, model, device: str) -> None:
    import random

    from .data import Encoded
    from .lora import ALL_TARGETS
    from .step import JobState, TrainSpec

    rng = random.Random(0)
    vocab = model.config.vocab_size
    L = min(1024, eng.micro_tokens)
    rows = []
    for n in [L] * max(1, eng.micro_tokens // L) + [64]:
        ids = [rng.randrange(1000, min(vocab, 150000)) for _ in range(n)]
        labels = [-100] * (n // 2) + ids[n // 2:]
        rows.append(Encoded(ids, labels, sum(1 for x in labels[1:] if x != -100)))
    spec = TrainSpec(r=64, alpha=128, targets=list(ALL_TARGETS), lr=1e-4, epochs=1, batch_size=len(rows), max_len=L,
                     seed=0)
    st = JobState("warmup", spec, rows, model, device)
    eng.step([st])
    del st


class Worker:
    def __init__(self, idx: int, device: str, model_factory: str, micro_tokens: int, policy: dict, in_q, out_q):
        import torch

        from .step import Engine

        self.idx, self.device, self.policy, self.in_q, self.out_q = idx, device, {**DEFAULT_POLICY, **policy}, in_q, out_q
        self.cuda = device.startswith("cuda")
        if self.cuda:
            torch.cuda.set_device(torch.device(device))
        t0 = time.time()
        self.model, ctx = build_model(model_factory, device)
        self.eng = Engine(self.model, ctx, device, micro_tokens=micro_tokens,
                          pad_id=getattr(self.model.config, "pad_token_id", None) or 0)
        self.base_micro_tokens = micro_tokens
        warm_s = _warmup(self.eng, self.model, device)
        self.info = {"device": device, "load_s": round(time.time() - t0 - warm_s, 1), "warmup_s": round(warm_s, 1)}
        if self.cuda:
            self.info["mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            self.info["micro_tokens"] = self.eng.micro_tokens
            act_gb = (torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()) / 2**30
            total_gb = torch.cuda.get_device_properties(torch.device(device)).total_memory / 2**30
            self.offload_gb = float(os.environ.get("SOUP_OFFLOAD_GB", 0) or max(1.0, total_gb - act_gb -
                                                                                 OFFLOAD_MARGIN_GB))
            self.info["offload_gb"] = round(self.offload_gb, 2)
            torch.cuda.empty_cache()
        self.pending: dict[str, dict] = {}  # id -> payload
        self.states: dict = {}  # id -> JobState (only once a job has been picked)
        self.errors: dict[str, int] = {}
        self.n_steps, self.busy_s, self.last_stats, self.last_step_jobs, self.tokens = 0, 0.0, 0.0, 0, 0
        self.last_used: dict[str, int] = {}  # id -> step number it last trained in (offload order: oldest first)
        self.clean_steps, self.n_ooms, self.n_offloads = 0, 0, 0
        self.timer = StepTimer()
        self.n_split = 0  # split-step chunks processed

    def log(self, text: str) -> None:
        self.out_q.put(("log", self.idx, text))

    def serve(self) -> None:
        self.out_q.put(("ready", self.idx, self.info))
        parent = os.getppid()
        while True:
            if os.getppid() != parent:  # the service is gone: free the GPU
                os._exit(0)
            try:
                self.iteration()
            except Exception:  # never let the worker die
                self.log("worker loop error: " + traceback.format_exc()[-2000:])
                time.sleep(0.5)

    def receive(self) -> None:
        msgs = []
        try:
            if not self.pending:
                msgs.append(self.in_q.get(timeout=1.0))
            while True:
                msgs.append(self.in_q.get_nowait())
        except queue.Empty:
            pass
        for m in msgs:
            if m[0] == "add":
                p = m[1]
                ex = p["examples"]
                p["est_step_tokens"] = sum(len(e.ids) for e in ex) / max(len(ex), 1) * min(p["spec"]["batch_size"],
                                                                                           len(ex))
                self.pending[p["id"]] = p

    def report(self) -> None:
        import torch

        if time.time() - self.last_stats < 2.0:
            return
        s = {"pending": len(self.pending), "active": len(self.states), "steps": self.n_steps,
             "last_step_jobs": self.last_step_jobs, "tokens": self.tokens,
             "busy_s": round(self.busy_s, 1), "micro_tokens": self.eng.micro_tokens, "ooms": self.n_ooms,
             "offloads": self.n_offloads, "split_chunks": self.n_split,
             "step_s_coef": [round(x, 5) for x in self.timer.coef()],
             "offloaded": sum(1 for st in self.states.values() if st.device.type == "cpu") if self.cuda else 0}
        if self.cuda:
            s["mem_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
            s["reserved_gb"] = round(torch.cuda.memory_reserved() / 2**30, 2)
            s["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        self.out_q.put(("stats", self.idx, s))
        self.last_stats = time.time()

    def iteration(self) -> None:
        import torch

        from .step import JobState, TrainSpec

        self.receive()
        self.report()
        if not self.pending:
            return
        for jid, p in self.pending.items():  # rows are needed to split a step; the state is small until trained
            if jid not in self.states:
                self.states[jid] = JobState(jid, TrainSpec(**p["spec"]), p["examples"], self.model, self.device)
        ids, limits = select(self.pending, self.states, self.policy, time.time(), self.timer)
        if self.cuda:
            self.offload(set(ids), self.offload_gb)
        batch = [self.states[j] for j in ids]
        self.last_step_jobs = len(batch)
        before = {s.job_id: s.done_steps for s in batch}
        step_tokens = sum(_rows_tokens(s.remaining_rows()[:limits.get(s.job_id)]) for s in batch if not s.finished)
        self.n_split += len(limits)
        t1 = time.time()
        try:
            self.eng.step(batch, limits)
        except torch.OutOfMemoryError:  # nothing was skipped: the step is recomputed next iteration
            self.n_ooms += 1
            self.clean_steps = 0
            self.offload(set(ids), 0.0)  # every paused job to CPU first
            torch.cuda.empty_cache()
            self.eng.micro_tokens = max(128, self.eng.micro_tokens // 2)
            self.log(f"OOM: paused jobs offloaded, micro_tokens -> {self.eng.micro_tokens}")
        except Exception:
            self.log(traceback.format_exc()[-2000:])
            for s in batch:
                if s.done_steps == before[s.job_id]:
                    self.errors[s.job_id] = self.errors.get(s.job_id, 0) + 1
                    if self.errors[s.job_id] >= MAX_JOB_ERRORS:  # never fail a job: deliver what it has
                        self.log(f"job {s.job_id}: giving up after errors, delivering as is")
                        s.restart_step()
                        s.done_steps = s.total_steps
        else:
            self.timer.add(step_tokens, time.time() - t1)
            self.clean_steps += 1
            if self.eng.micro_tokens < self.base_micro_tokens and self.clean_steps >= REGROW_STEPS:
                self.eng.micro_tokens = min(self.base_micro_tokens, self.eng.micro_tokens * 2)
                self.clean_steps = 0
                self.log(f"micro_tokens back up to {self.eng.micro_tokens}")
        self.busy_s += time.time() - t1
        self.n_steps += 1
        for jid in ids:
            self.last_used[jid] = self.n_steps
        self.tokens += step_tokens
        for s in batch:
            if s.done_steps != before[s.job_id]:
                self.out_q.put(("progress", s.job_id, s.done_steps, s.last_loss))
            if s.finished:
                self.finish(s)

    def offload(self, keep: set, limit_gb: float) -> None:
        """While allocated GPU memory is above limit_gb, move paused jobs (not in `keep`), least recently trained
        first, to CPU RAM. Engine.step brings a job back when it is picked again."""
        import torch

        limit = limit_gb * 2**30
        if torch.cuda.memory_allocated() <= limit:
            return
        paused = [st for jid, st in self.states.items() if jid not in keep and st.device.type != "cpu"]
        for st in sorted(paused, key=lambda st: self.last_used.get(st.job_id, 0)):
            st.move("cpu")
            self.n_offloads += 1
            if torch.cuda.memory_allocated() <= limit:
                break

    def finish(self, st) -> None:
        from .export import adapter_tar
        from .model import BASE_MODEL

        p = self.pending[st.job_id]
        tmp = p["tar_path"] + ".tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(adapter_tar(st.lora, BASE_MODEL))
            os.replace(tmp, p["tar_path"])  # the tar exists before the job is reported done
        except Exception:  # keep the job; the next iteration retries the export
            self.log("export failed: " + traceback.format_exc()[-1500:])
            return
        self.pending.pop(st.job_id)
        self.states.pop(st.job_id, None)
        self.last_used.pop(st.job_id, None)
        self.out_q.put(("done", st.job_id, st.done_steps, st.last_loss, time.time()))


def run(idx: int, device: str, model_factory: str, micro_tokens: int, policy: dict, in_q, out_q) -> None:
    try:
        w = Worker(idx, device, model_factory, micro_tokens, policy, in_q, out_q)
    except Exception:
        out_q.put(("log", idx, "worker start failed: " + traceback.format_exc()[-3000:]))
        raise
    w.serve()
