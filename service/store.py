"""Job table: ids, tokens, state machine (queued -> running -> done), adapter tar paths. Thread-safe."""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from dataclasses import dataclass, field


@dataclass
class Job:
    id: str
    token: str
    tier: str
    arrival: float
    total_steps: int
    deadline: float
    est_s: float
    status: str = "queued"
    done_steps: int = 0
    loss: float | None = None
    done_at: float | None = None
    tar_path: str | None = None
    gpu: int | None = None
    extra: dict = field(default_factory=dict)

    def public(self) -> dict:
        return {"status": self.status, "done_steps": self.done_steps, "total_steps": self.total_steps,
                "loss": self.loss, "done_at": self.done_at}


class Store:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def new_job(self, tier: str, total_steps: int, deadline_after_s: float, est_s: float) -> Job:
        now = time.time()
        with self.lock:
            while True:  # the service's own id: a client job_id is never used as a key
                jid = secrets.token_hex(12)
                if jid not in self._jobs:
                    break
            job = Job(jid, secrets.token_urlsafe(32), tier, now, total_steps, now + deadline_after_s, est_s)
            self._jobs[jid] = job
        return job

    def authorized(self, job_id: str, authorization: str | None) -> Job | None:
        """The job if the bearer token is its own, else None (unknown id, no/wrong/other token look the same)."""
        token = ""
        if authorization and authorization[:7].lower() == "bearer ":
            token = authorization[7:].strip()
        with self.lock:
            job = self._jobs.get(job_id)
        expected = job.token if job else secrets.token_urlsafe(32)  # same work whether the job exists or not
        ok = hmac.compare_digest(token.encode(), expected.encode())
        return job if job and ok else None

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        with self.lock:
            return list(self._jobs.values())
