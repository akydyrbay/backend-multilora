"""Service entrypoint: start the per-device workers and the tokenizer pool, serve the API on 127.0.0.1:8000.
GET /v1/stats returns 503 until every worker has loaded the model and warmed up.

Environment (all optional): SOUP_DEVICES (e.g. "cuda:0,cuda:1"; default every GPU, else "cpu"),
SOUP_MODEL_FACTORY ("hf" or "module:function" for tests), SOUP_MICRO_TOKENS, SOUP_STEP_TOKENS,
SOUP_STEP_TOKENS_FAST, SOUP_MAX_JOBS, SOUP_FAST_BUDGETS, SOUP_FAST_SLACK, SOUP_TOKENIZER_WORKERS,
SOUP_ADAPTER_DIR, SOUP_PORT.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import threading

import uvicorn

from .api import create_app
from .engine.model import model_path
from .scheduler import Backend
from .store import Store
from .tokenize import TokenizerPool


def default_devices() -> list[str]:
    import torch

    n = torch.cuda.device_count()
    return [f"cuda:{i}" for i in range(n)] if n else ["cpu"]


def build():
    env = os.environ.get
    devices = [d for d in env("SOUP_DEVICES", "").split(",") if d] or default_devices()
    store = Store()
    policy = {"step_tokens": int(env("SOUP_STEP_TOKENS", "4096")),
              "step_tokens_fast": int(env("SOUP_STEP_TOKENS_FAST", "2048")),
              "max_jobs": int(env("SOUP_MAX_JOBS", "64")),
              "fast_budgets": tuple(int(x) for x in env("SOUP_FAST_BUDGETS", "4096,6144").split(",") if x),
              "fast_slack": float(env("SOUP_FAST_SLACK", "0.7"))}
    backend = Backend(store, devices, model_factory=env("SOUP_MODEL_FACTORY", "hf"),
                      micro_tokens=int(env("SOUP_MICRO_TOKENS", "4096")), policy=policy,
                      adapter_dir=env("SOUP_ADAPTER_DIR", "/tmp/soup-adapters"))
    tokpool = TokenizerPool(model_path(), workers=int(env("SOUP_TOKENIZER_WORKERS", "2")))
    app = create_app(store, backend, tokpool, model_path())
    return app, backend, tokpool


def main() -> None:
    app, backend, tokpool = build()
    backend.start()

    def stop(signum, _frame):  # take the workers and tokenizer processes down with the service
        backend.stop()
        tokpool.pool.shutdown(wait=False, cancel_futures=True)
        for p in mp.active_children():
            p.kill()
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def warm_tokenizers():
        tokpool.warm()
        app.state.service["tok_ready"] = True

    threading.Thread(target=warm_tokenizers, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("SOUP_PORT", "8000")), log_level="warning",
                access_log=False)


if __name__ == "__main__":
    main()
