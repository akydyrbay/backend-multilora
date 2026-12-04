# backend-multilora

A service that trains LoRA adapters for many users on one frozen Qwen3-0.6B (Kaggle 2× T4), sharing training
steps across jobs. Built for the Kaggle competition `soup-backend-multi-lora`.

## Run

```bash
bash run.sh   # installs pinned deps, downloads the model, serves http://127.0.0.1:8000
curl http://127.0.0.1:8000/v1/stats   # 503 while starting, 200 when ready
```

## Local development (CPU)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
```

GPU runs and the harness (`run_stand.sh`) run on Kaggle; see `tools/kaggle_dev.py` (a notebook cell that clones the repo and runs a dev tool).
