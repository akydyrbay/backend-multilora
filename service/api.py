"""HTTP API: the four endpoints of brief §1.2 on 127.0.0.1:8000.

- POST /v1/jobs: 200 {job_id, token, tier, deadline}; invalid job -> 400 (never 422).
- GET /v1/jobs/{id} and /v1/jobs/{id}/adapter: Bearer token of that job, else the same 404 as an unknown job;
  adapter not ready -> 409; ready -> a tar of exactly adapter_config.json + adapter_model.safetensors.
- GET /v1/stats: 503 until both workers are loaded and warmed up, then 200 with counters.
"""

from __future__ import annotations

import json
import math
import threading
import time
import traceback
from collections import Counter

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from . import cost
from .engine.data import encode
from .engine.step import TrainSpec
from .schemas import BadRequest, parse
from .store import Store

NOT_FOUND = {"detail": "Not Found"}  # identical to FastAPI's own 404 for an unknown route


def _not_found() -> JSONResponse:
    return JSONResponse(NOT_FOUND, status_code=404)


def _bad(msg: str) -> JSONResponse:
    return JSONResponse({"detail": msg}, status_code=400)


def create_app(store: Store, backend, tokpool, model_path: str) -> FastAPI:
    # FastAPI's native OpenTelemetry turns itself on when the environment has a global provider (Kaggle does), and
    # then crashes every request on an incompatible opentelemetry install. We never use it: keep it off.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None,
                  telemetry={"tracing": False, "metrics": False, "logs": False})
    state = {"tok_ready": False, "fallback_tok": None, "posted": 0, "dispatched": 0, "dispatch_errors": 0,
             "tokenize_s": 0.0}
    lock = threading.Lock()

    @app.exception_handler(RequestValidationError)
    async def _validation(_req, _exc):
        return _bad("invalid request")

    def _fallback_encode(examples, max_len):
        with lock:
            if state["fallback_tok"] is None:
                from transformers import AutoTokenizer

                state["fallback_tok"] = AutoTokenizer.from_pretrained(model_path)
        return [encode(e, state["fallback_tok"], max_len) for e in examples]

    def _dispatch(job, req, spec, fut, t0):
        try:
            try:
                examples = fut.result()
            except Exception:  # pool trouble: tokenize here rather than lose the job
                traceback.print_exc()
                examples = _fallback_encode(req.examples, req.max_len)
            c = cost.job_cost([len(e.ids) for e in examples], req.batch_size, req.epochs, req.max_len)
            with store.lock:
                job.est_s = c.est_baseline_s
                job.deadline = job.arrival + cost.deadline_after_s(job.tier, c.est_baseline_s)
            with lock:
                state["tokenize_s"] += time.time() - t0
                state["dispatched"] += 1
            backend.submit(job, spec, examples, c)
            job.extra["dispatched_at"] = time.time()
        except Exception:
            traceback.print_exc()
            with lock:
                state["dispatch_errors"] += 1

    @app.post("/v1/jobs")
    async def post_job(request: Request):
        try:
            body = json.loads(await request.body())
        except (ValueError, UnicodeDecodeError):
            return _bad("body is not valid JSON")
        try:
            req = parse(body)
        except BadRequest as e:
            return _bad(str(e))
        n = len(req.examples)
        total_steps = math.ceil(n / req.batch_size) * req.epochs
        approx = [min(req.max_len, 20 + (len(str(e.get("instruction", ""))) + len(str(e.get("input") or "")) +
                                         len(str(e.get("output", "")))) // 4) for e in req.examples]
        est = cost.job_cost(approx, req.batch_size, req.epochs, req.max_len).est_baseline_s
        job = store.new_job(req.tier, total_steps, cost.deadline_after_s(req.tier, est), est)
        spec = TrainSpec(req.r, req.alpha, req.targets, req.lr, req.epochs, req.batch_size, req.max_len, req.seed)
        t0 = time.time()
        fut = tokpool.submit(req.examples, req.max_len)
        fut.add_done_callback(lambda f: threading.Thread(target=_dispatch, args=(job, req, spec, f, t0),
                                                         daemon=True).start())
        state["posted"] += 1
        return {"job_id": job.id, "token": job.token, "tier": job.tier, "deadline": job.deadline}

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, request: Request):
        job = store.authorized(job_id, request.headers.get("authorization"))
        if job is None:
            return _not_found()
        with store.lock:
            return job.public()

    @app.get("/v1/jobs/{job_id}/adapter")
    def get_adapter(job_id: str, request: Request):
        job = store.authorized(job_id, request.headers.get("authorization"))
        if job is None:
            return _not_found()
        with store.lock:
            path = job.tar_path if job.status == "done" else None
        if path is None:
            return JSONResponse({"detail": "adapter not ready"}, status_code=409)
        return FileResponse(path, media_type="application/x-tar")

    @app.get("/v1/stats")
    def stats():
        if not (backend.ready and state["tok_ready"]):
            return JSONResponse({"ready": False, "backend": backend.stats()}, status_code=503)
        jobs = store.all()
        return {"ready": True, "jobs": len(jobs), "by_status": Counter(j.status for j in jobs),
                "by_tier": Counter(j.tier for j in jobs), "posted": state["posted"],
                "dispatched": state["dispatched"], "dispatch_errors": state["dispatch_errors"],
                "tokenize_s_total": round(state["tokenize_s"], 2), "backend": backend.stats()}

    app.state.service = state
    return app
