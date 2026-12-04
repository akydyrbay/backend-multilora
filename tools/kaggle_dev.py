"""Kaggle dev cell (GPU T4 x2, internet on, competition data attached): clone the repo at REF, copy the harness kit,
install pinned deps as run.sh does, then run a dev tool. Paste into one notebook cell; edit REF/TOOL as needed.
"""

import glob
import os
import shutil
import subprocess

REPO = "https://github.com/akydyrbay/backend-multilora.git"
REF = "main"
TOOL = "tools/quick_check.py --kit /kaggle/working/stand"  # or: tools/check_single_job.py --kit /kaggle/working/stand
W, SOL = "/kaggle/working", "/kaggle/working/solution"


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        raise SystemExit(f"failed: {cmd}")


kit = os.path.dirname(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True)[0])
shutil.copytree(kit, f"{W}/stand", dirs_exist_ok=True)
shutil.rmtree(SOL, ignore_errors=True)
sh(f"git clone -q {REPO} {SOL} && cd {SOL} && git checkout -q {REF} && git log --oneline -1")
sh(f"cd {SOL} && python -c 'import torch; print(\"torch==\" + torch.__version__)' > /tmp/c.txt && "
   f"pip install -q --disable-pip-version-check -r requirements.txt -c /tmp/c.txt 2>&1 | tail -1; "
   f"pip uninstall -y -q torchao")
sh(f"cd {SOL} && PYTHONPATH={SOL} python {TOOL}")
