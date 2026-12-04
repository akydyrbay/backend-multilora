"""Service entrypoint.

Phase 0: a stub that proves the environment (deps, model cache, GPUs) and answers GET /v1/stats.
/v1/stats returns 503 until startup checks finish, then 200. Later phases add the job API and GPU workers.
"""

from __future__ import annotations

import os
import threading
import time

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

HOST = "127.0.0.1"
PORT = int(os.environ.get("SOUP_PORT", "8000"))

app = FastAPI()
_state: dict = {"ready": False, "started_at": time.time()}


def _startup_checks() -> None:
    import torch
    from transformers import AutoTokenizer

    model_path = os.environ.get("SOUP_MODEL_PATH", "Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(model_path)  # must work offline
    _state.update(
        cuda_devices=torch.cuda.device_count(),
        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        vocab_size=tok.vocab_size,
        ready_after_s=round(time.time() - _state["started_at"], 1),
        ready=True,
    )


@app.get("/v1/stats")
def stats() -> JSONResponse:
    if not _state["ready"]:
        return JSONResponse({"ready": False}, status_code=503)
    return JSONResponse(_state)


def main() -> None:
    threading.Thread(target=_startup_checks, daemon=True).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
