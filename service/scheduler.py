"""Backend: owns the per-device worker processes, decides which device trains which job, applies worker events.

- Fast jobs go to a device at once: the one with the least outstanding fast work.
- Batch jobs wait in one global backlog and are admitted to a device only when that device's shared step has room
  (its admitted batch jobs' step tokens stay within the budget). Devices never build private queues, so both drain
  together and the last jobs do not pile up on one device.
- Backlog order: earliest deadline first; when the predicted completion (fluid model: all queued tokens at the
  measured training rate) says a job would miss its window, the largest job so far is moved to the end
  (Moore-Hodgson), which maximises the number of jobs on time under overload (burst).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass

from .cost import JobCost
from .engine import worker
from .store import Job, Store

DEFAULT_RATE = 1500.0  # trained tokens/s per device until measured


@dataclass(eq=False)  # identity: list.remove must never match another job's item
class Item:
    job: Job
    spec: object
    examples: list
    cost: JobCost

    @property
    def deadline(self) -> float:
        return self.job.deadline


def order_backlog(items: list[Item], start: float, rate: float, remaining=lambda it: it.cost.tokens) -> list[Item]:
    """EDF with Moore-Hodgson: drop (to the end) the largest job whenever the fluid schedule misses a deadline."""
    edf = sorted(items, key=lambda it: (it.deadline, it.job.arrival))
    t, kept, doomed = start, [], []
    for it in edf:
        kept.append(it)
        t += remaining(it) / rate
        if t > it.deadline:
            big = max(kept, key=remaining)
            kept.remove(big)
            doomed.append(big)
            t -= remaining(big) / rate
    return kept + sorted(doomed, key=lambda it: (it.deadline, it.job.arrival))


class Backend:
    def __init__(self, store: Store, devices: list[str], model_factory: str = "hf", micro_tokens: int = 4096,
                 policy: dict | None = None, adapter_dir: str = "/tmp/soup-adapters") -> None:
        self.store, self.devices, self.adapter_dir = store, devices, adapter_dir
        self.policy = {**worker.DEFAULT_POLICY, **(policy or {})}
        os.makedirs(adapter_dir, exist_ok=True)
        ctx = mp.get_context("spawn")
        self.out_q = ctx.Queue()
        self.in_qs = [ctx.Queue() for _ in devices]
        self.procs = [ctx.Process(target=worker.run, args=(i, d, model_factory, micro_tokens, self.policy,
                                                           self.in_qs[i], self.out_q), daemon=True,
                                  name=f"gpu-worker-{i}")
                      for i, d in enumerate(devices)]
        self.ready_info: dict[int, dict] = {}
        self.worker_stats: dict[int, dict] = {}
        self.lock = threading.RLock()
        self.backlog: list[Item] = []
        self.assigned: list[dict[str, Item]] = [{} for _ in devices]  # device -> job id -> item (not done yet)
        self.seq = 0
        self.logs: list[str] = []

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> None:
        for p in self.procs:
            p.start()
        threading.Thread(target=self._events, daemon=True, name="worker-events").start()
        threading.Thread(target=self._ticker, daemon=True, name="dispatch-ticker").start()

    def stop(self) -> None:
        for p in self.procs:
            if p.is_alive():
                p.kill()

    @property
    def ready(self) -> bool:
        return len(self.ready_info) == len(self.devices) and all(p.is_alive() for p in self.procs)

    # ---------------------------------------------------------------- dispatch

    def rate(self, g: int) -> float:
        s = self.worker_stats.get(g, {})
        if s.get("busy_s", 0) > 5 and s.get("tokens", 0) > 0:
            return s["tokens"] / s["busy_s"]
        return DEFAULT_RATE

    def remaining_tokens(self, it: Item) -> float:
        j = it.job
        return it.cost.tokens * (1 - j.done_steps / max(j.total_steps, 1))

    def batch_step_tokens(self, g: int) -> float:
        return sum(it.cost.step_tokens for it in self.assigned[g].values() if it.job.tier == "batch")

    def fast_work(self, g: int) -> float:
        return sum(self.remaining_tokens(it) for it in self.assigned[g].values() if it.job.tier == "fast")

    def submit(self, job: Job, spec, examples: list, cost: JobCost) -> None:
        it = Item(job, spec, examples, cost)
        with self.lock:
            if job.tier == "fast":
                g = min(range(len(self.devices)), key=lambda i: (self.fast_work(i), self.batch_step_tokens(i)))
                self._send(g, it)
            else:
                self.backlog.append(it)
            self._pump()

    def _send(self, g: int, it: Item) -> None:
        self.seq += 1
        it.job.gpu = g
        self.assigned[g][it.job.id] = it
        payload = {"id": it.job.id, "tier": it.job.tier, "arrival": it.job.arrival, "deadline": it.job.deadline,
                   "prio": self.seq, "spec": asdict(it.spec), "examples": it.examples,
                   "tar_path": os.path.join(self.adapter_dir, f"{it.job.id}.tar")}
        self.in_qs[g].put(("add", payload))

    def _pump(self) -> None:
        """Admit backlog jobs, in priority order, to devices whose next shared step has room."""
        with self.lock:
            if not self.backlog:
                return
            n = len(self.devices)
            total_rate = sum(self.rate(g) for g in range(n))
            ahead = sum(self.remaining_tokens(it) for g in range(n) for it in self.assigned[g].values())
            order = order_backlog(self.backlog, time.time() + ahead / total_rate, total_rate, self.remaining_tokens)
            budget = self.policy["step_tokens"]
            for it in order:
                g = min(range(n), key=lambda i: (self.batch_step_tokens(i), self.fast_work(i)))
                used = self.batch_step_tokens(g)
                if used > 0 and used + it.cost.step_tokens > budget:
                    break  # no device has room: keep priority order, do not skip ahead
                self.backlog.remove(it)
                self._send(g, it)

    def _ticker(self) -> None:
        while True:
            time.sleep(0.25)
            try:
                self._pump()
            except Exception as e:  # keep dispatching whatever happens
                print(f"dispatch error: {e!r}", file=sys.stderr, flush=True)

    # ---------------------------------------------------------------- events

    def _events(self) -> None:
        while True:
            m = self.out_q.get()
            kind = m[0]
            if kind == "ready":
                self.ready_info[m[1]] = m[2]
                print(f"worker {m[1]} ready: {m[2]}", flush=True)
            elif kind == "stats":
                self.worker_stats[m[1]] = m[2]
            elif kind == "log":
                line = f"worker {m[1]}: {m[2]}"
                print(line, file=sys.stderr, flush=True)
                self.logs = (self.logs + [line[-500:]])[-20:]
            elif kind in ("progress", "done"):
                job = self.store.get(m[1])
                if job is None:
                    continue
                with self.store.lock:
                    job.done_steps, job.loss = m[2], m[3]
                    if kind == "progress":
                        job.status = "running"
                    else:
                        job.tar_path = os.path.join(self.adapter_dir, f"{job.id}.tar")
                        job.done_at = m[4]
                        job.status = "done"
                if kind == "done":
                    with self.lock:
                        if job.gpu is not None:
                            self.assigned[job.gpu].pop(job.id, None)
                    self._pump()

    def stats(self) -> dict:
        with self.lock:
            return {"devices": self.devices, "ready": self.ready_info, "workers": self.worker_stats,
                    "backlog": len(self.backlog), "assigned": [len(a) for a in self.assigned],
                    "batch_step_tokens": [round(self.batch_step_tokens(g)) for g in range(len(self.devices))],
                    "rate_tok_s": [round(self.rate(g)) for g in range(len(self.devices))],
                    "alive": [p.is_alive() for p in self.procs], "exitcodes": [p.exitcode for p in self.procs],
                    "recent_logs": self.logs[-5:], "time": time.time()}
