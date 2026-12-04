"""Kaggle cell: the full harness run (GPU T4 x2, internet on, competition data attached). About 40 minutes.
Clones the repo at REF into /kaggle/working/solution, installs what the harness itself needs (as the kit README says),
runs `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out` and prints the score table.
The results folder stays in the notebook output (adapters removed to keep the output small).
"""

import glob
import os
import shutil
import subprocess

REPO = "https://github.com/akydyrbay/backend-multilora.git"
REF = "main"  # pin a commit SHA for the submission
W, SOL, OUT = "/kaggle/working", "/kaggle/working/solution", "/kaggle/working/stand-out"


def sh(cmd: str, check: bool = True) -> None:
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode and check:
        raise SystemExit(f"failed: {cmd}")


kit = os.path.dirname(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True)[0])
shutil.copytree(kit, f"{W}/stand", dirs_exist_ok=True)
shutil.rmtree(SOL, ignore_errors=True)
shutil.rmtree(OUT, ignore_errors=True)
sh(f"git clone -q {REPO} {SOL} && cd {SOL} && git checkout -q {REF} && git log --oneline -1")
sh("pip install -q --disable-pip-version-check 'soup-cli[train]==0.78.0' 2>&1 | tail -1; pip uninstall -y -q torchao",
   check=False)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh(f"bash {W}/stand/run_stand.sh {SOL} {OUT}", check=False)
sh(f"cat {OUT}/score.md", check=False)
sh(f"grep -E 'worker [0-9]' {OUT}/solution.log | tail -30", check=False)
sh(f"rm -rf {OUT}/drive/adapters {OUT}/iso/adapters", check=False)
