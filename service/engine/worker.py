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
# the limit directly. They come back when picked again.
OFFLOAD_MARGIN_GB = 1.0
REGROW_STEPS = 100  # clean steps after an OOM before micro_tokens is doubled back towards its configured value


def build_model(model_factory: str, device: str):
    import torch

    from .model import load_base, prepare

    if model_factory == "hf":
        return load_base(device)
    mod, fn = model_factory.split(":")
    model = getattr(importlib.import_module(mod), fn)().to(torch.device(device))
    return model, prepare(model)


DEFAULT_POLICY = {"step_tokens": 4096, "step_tokens_fast": 2048, "max_jobs": 64}


def select(pending: dict, states: dict, policy: dict) -> list[str]:
    """The jobs of the next shared step. Every fast job is in it (earliest deadline first); batch jobs join in the
    backend's priority order while the step's
    tokens (sum of each job's current-step row lengths) stay within the budget: a smaller budget while a fast job is
    in the step, so fast steps stay short. A batch job bigger than the budget runs when the step is otherwise empty."""
    def tokens(p):
        st = states.get(p["id"])
        return sum(len(e.ids) for e in st.current_rows()) if st is not None else p["est_step_tokens"]

    order = sorted(pending.values(), key=lambda p: (p["tier"] != "fast",
                                                    p.get("deadline", 0) if p["tier"] == "fast" else p.get("prio", 0),
                                                    p["arrival"]))
    has_fast = order[0]["tier"] == "fast"
    budget = policy["step_tokens_fast"] if has_fast else policy["step_tokens"]
    chosen, used = [], 0
    for p in order:
        if len(chosen) >= policy["max_jobs"]:
            break
        t = tokens(p)
        if p["tier"] == "fast" or not chosen or used + t <= budget:
            chosen.append(p["id"])
            used += t
    return chosen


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
             "offloads": self.n_offloads,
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
        ids = select(self.pending, self.states, self.policy)
        if self.cuda:
            self.offload(set(ids), self.offload_gb)
        for jid in ids:
            if jid not in self.states:
                p = self.pending[jid]
                self.states[jid] = JobState(jid, TrainSpec(**p["spec"]), p["examples"], self.model, self.device)
        batch = [self.states[j] for j in ids]
        self.last_step_jobs = len(batch)
        before = {s.job_id: s.done_steps for s in batch}
        step_tokens = sum(len(e.ids) for s in batch if not s.finished for e in s.current_rows())
        t1 = time.time()
        try:
            self.eng.step(batch)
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
                        s.done_steps = s.total_steps
        else:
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
