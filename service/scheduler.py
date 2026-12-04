"""Backend: owns the per-device worker processes, places jobs on devices, applies worker events to the store."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from dataclasses import asdict

from .engine import worker
from .store import Job, Store


class Backend:
    def __init__(self, store: Store, devices: list[str], model_factory: str = "hf", micro_tokens: int = 4096,
                 policy: dict | None = None, adapter_dir: str = "/tmp/soup-adapters") -> None:
        self.store, self.devices, self.adapter_dir = store, devices, adapter_dir
        os.makedirs(adapter_dir, exist_ok=True)
        ctx = mp.get_context("spawn")
        self.out_q = ctx.Queue()
        self.in_qs = [ctx.Queue() for _ in devices]
        self.procs = [ctx.Process(target=worker.run, args=(i, d, model_factory, micro_tokens, policy or {}, self.in_qs[i],
                                                           self.out_q), daemon=True, name=f"gpu-worker-{i}")
                      for i, d in enumerate(devices)]
        self.ready_info: dict[int, dict] = {}
        self.worker_stats: dict[int, dict] = {}
        self.load = [0.0] * len(devices)  # outstanding estimated seconds per device
        self.fast = [0] * len(devices)  # outstanding fast jobs per device
        self.lock = threading.Lock()
        self.logs: list[str] = []

    def start(self) -> None:
        for p in self.procs:
            p.start()
        threading.Thread(target=self._events, daemon=True, name="worker-events").start()

    def stop(self) -> None:
        for p in self.procs:
            if p.is_alive():
                p.kill()

    @property
    def ready(self) -> bool:
        return len(self.ready_info) == len(self.devices) and all(p.is_alive() for p in self.procs)

    def submit(self, job: Job, spec, examples: list) -> None:
        with self.lock:  # a fast job goes where the least fast work is; a batch job where the least work is
            key = (lambda i: (self.fast[i], self.load[i])) if job.tier == "fast" else (lambda i: self.load[i])
            g = min(range(len(self.devices)), key=key)
            self.load[g] += job.est_s
            self.fast[g] += job.tier == "fast"
        job.gpu = g
        payload = {"id": job.id, "tier": job.tier, "arrival": job.arrival, "spec": asdict(spec), "examples": examples,
                   "tar_path": os.path.join(self.adapter_dir, f"{job.id}.tar")}
        self.in_qs[g].put(("add", payload))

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
                        self.load[job.gpu] = max(0.0, self.load[job.gpu] - job.est_s)
                        self.fast[job.gpu] -= job.tier == "fast"

    def stats(self) -> dict:
        return {"devices": self.devices, "ready": self.ready_info, "workers": self.worker_stats,
                "load_s": [round(x, 1) for x in self.load], "fast_outstanding": self.fast, "alive": [p.is_alive() for p in self.procs], "exitcodes": [p.exitcode for p in self.procs],
                "recent_logs": self.logs[-5:], "time": time.time()}
