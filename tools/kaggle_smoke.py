"""Phase 0 Kaggle smoke test. Paste into one notebook cell (GPU T4 x2, internet on, competition data attached).

Checks: the repo clones at a pinned ref, `bash run.sh` reaches /v1/stats 200 within 5 minutes, deps import without
the torchao/PEFT error, PEFT builds a LoRA on the real model on GPU, and prints the harness kit's contents.
"""

import glob
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request

REPO = "https://github.com/akydyrbay/backend-multilora.git"  # set before running
REF = "main"  # pin a commit SHA for real runs
W = "/kaggle/working"
SOL = f"{W}/solution"


def sh(cmd: str) -> int:
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True).returncode


# Harness kit: copy it out of the read-only input folder.
kit = os.path.dirname(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True)[0])
shutil.copytree(kit, f"{W}/stand", dirs_exist_ok=True)
sh(f"ls -la {W}/stand")
print(json.dumps(json.load(open(f"{W}/stand/contest.json")), indent=1)[:4000])

# Solution at the pinned ref.
shutil.rmtree(SOL, ignore_errors=True)
sh(f"git clone -q {REPO} {SOL} && cd {SOL} && git checkout -q {REF} && git log --oneline -1")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g")

# Startup: time until /v1/stats returns 200.
t0 = time.time()
p = subprocess.Popen(f"cd {SOL} && exec bash run.sh > {W}/run.log 2>&1", shell=True, start_new_session=True)
ready = None
while time.time() - t0 < 300 and p.poll() is None:
    try:
        body = urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2).read()
        ready = time.time() - t0
        break
    except Exception:
        time.sleep(1)
sh(f"tail -30 {W}/run.log")
print("READY AFTER", None if ready is None else round(ready, 1), "s;", body.decode() if ready else "")
assert ready is not None and ready < 300, "service not ready within 5 minutes"

# PEFT can build a LoRA on the real model (fails with the image's torchao 0.10).
sh(
    "python - <<'EOF'\n"
    "import torch, peft, transformers\n"
    "from transformers import AutoModelForCausalLM\n"
    "m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B', dtype=torch.float16).cuda()\n"
    "c = peft.LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=['q_proj','v_proj'])\n"
    "pm = peft.get_peft_model(m, c); pm.print_trainable_parameters()\n"
    "print('PEFT OK', torch.__version__, transformers.__version__, peft.__version__)\n"
    "EOF"
)
os.killpg(p.pid, signal.SIGTERM)
