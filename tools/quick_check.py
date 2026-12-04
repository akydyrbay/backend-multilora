"""Dev tool (Kaggle, GPU): the harness's quick chain against the real service. Starts `bash run.sh`, waits for
readiness, runs fake_ref + stand_drive --quick (API checks, small scenarios), stops the service, then scores every
delivered adapter with stand_quality --quick (checks they load with PEFT; the fake reference makes Δ meaningless).

    python tools/quick_check.py --kit /kaggle/working/stand
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd: str, cwd: str) -> int:
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, cwd=cwd).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", default="/kaggle/working/quick")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = os.path.join(args.out, "solution.log")
    p = subprocess.Popen(f"exec bash run.sh > {log} 2>&1", shell=True, cwd=ROOT, start_new_session=True)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2).read()
            break
        except Exception:
            if time.time() - t0 > 300 or p.poll() is not None:
                os.system(f"tail -60 {log}")
                raise SystemExit("service not ready within 5 minutes")
            time.sleep(1)
    print(f"READY after {time.time() - t0:.1f} s", flush=True)
    ref = os.path.join(args.out, "ref-quick.json")
    py = sys.executable
    try:
        sh(f"{py} fake_ref.py Qwen/Qwen3-0.6B {ref}", args.kit)
        sh(f"{py} stand_drive.py --reference {ref} --out {args.out} --quick", args.kit)
        print(urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=5).read().decode()[:3000], flush=True)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(5)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    os.system(f"grep -E 'worker [0-9]' {log} | tail -20")
    sh(f"{py} stand_quality.py --drive {args.out} --reference {ref} --quick", args.kit)
    d = json.load(open(os.path.join(args.out, "drive.json")))
    q = json.load(open(os.path.join(args.out, "quality.json")))
    print("API", json.dumps(d["api_checks"]))
    for n, s in d["scenarios"].items():
        print(n, json.dumps({k: s["metrics"][k] for k in ("n_jobs", "n_done", "in_sla", "makespan_s")}))
    print("ADAPTERS", {k: round(v["loss"], 4) if "loss" in v else v.get("error", "")[-200:]
                       for k, v in q["per_job"].items()}, "not delivered:", q["not_delivered"])
    ok = d["api_checks"].get("pass") and not q["not_delivered"] and all("loss" in v for v in q["per_job"].values())
    print("QUICK OK" if ok else "QUICK FAILED", flush=True)


if __name__ == "__main__":
    main()
