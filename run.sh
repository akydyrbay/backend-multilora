#!/usr/bin/env bash
# Starts the multi-LoRA training service on http://127.0.0.1:8000 (Kaggle 2x T4).
# Network is used only in this script, before readiness. The service is ready when GET /v1/stats returns 200.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY="$(command -v python3 || command -v python)"
T0=$(date +%s)

# 1. Pinned dependencies. Keep the image's CUDA torch: pin it as a constraint so nothing pulls another build.
"$PY" -c 'import torch; print("torch==" + torch.__version__)' > /tmp/soup-constraints.txt
"$PY" -m pip install -q --disable-pip-version-check -r requirements.txt -c /tmp/soup-constraints.txt 2>&1 | tail -3 || true
# torchao 0.10 from the image breaks LoRA in current PEFT.
"$PY" -m pip uninstall -y -q torchao 2>/dev/null || true
"$PY" - <<'EOF'
import peft, soup_cli, torch, transformers  # fail fast here, not after readiness
print(f"deps ok: torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, "
      f"cuda devices {torch.cuda.device_count()}", flush=True)
EOF

# 2. Base model: the full snapshot, so the cache is valid once offline mode is set.
"$PY" - <<'EOF'
from huggingface_hub import snapshot_download
open("/tmp/soup-model-path", "w").write(snapshot_download("Qwen/Qwen3-0.6B"))
EOF
export SOUP_MODEL_PATH="$(cat /tmp/soup-model-path)"
echo "setup done in $(( $(date +%s) - T0 )) s, model at $SOUP_MODEL_PATH"

# 3. No network from here on.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m service.main
