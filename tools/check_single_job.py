"""Dev tool (Kaggle, GPU): train open-seed jobs one at a time with our engine and score them with the harness's
own evaluation (soup_ref.eval_worker), against reference.json. Not part of the service; reads the harness kit.

    python tools/check_single_job.py --kit /kaggle/working/stand [--jobs st-00,he-03,ti-05] [--n 6]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def pick(ref, sc, wanted, n):
    jobs = {j["job_id"]: j for js in sc.values() for j in js}
    if wanted:
        return [jobs[k] for k in wanted]
    out = []  # a spread: steady, burst, the largest/longest hetero ones, tiny bs=1
    he = sorted(sc["hetero"], key=lambda j: -j["train"]["max_len"] * j["lora"]["r"])
    for j in [sc["steady"][0], sc["burst"][0], he[0], he[1], sc["hetero"][0]] + \
             [j for j in sc["tiny"] if j["train"]["batch_size"] == 1][:2]:
        if j not in out:
            out.append(j)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--jobs", default="")
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--micro-tokens", type=int, default=4096)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    sys.path.insert(0, args.kit)
    import soup_ref as S
    import torch
    from huggingface_hub import snapshot_download

    from service.engine.data import encode
    from service.engine.export import adapter_tar
    from service.engine.model import load_base
    from service.engine.step import Engine, JobState, TrainSpec

    ref = json.load(open(os.path.join(args.kit, "reference.json")))
    model_path = snapshot_download(S.MODEL)
    os.environ["SOUP_MODEL_PATH"] = model_path
    fit = S.Fitter(model_path)
    t0 = time.time()
    sc = S.build_scenarios(S.load_dolly(), fit, False, seed=ref["seed"])
    print(f"scenarios built in {time.time() - t0:.0f}s", flush=True)
    jobs = pick(ref, sc, [k for k in args.jobs.split(",") if k], args.n)

    cuda = args.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    model, ctx = load_base(args.device)
    eng = Engine(model, ctx, args.device, micro_tokens=args.micro_tokens, pad_id=fit.tok.pad_token_id)
    out_root = tempfile.mkdtemp(prefix="adapters-")
    items, rows = [], []
    for j in jobs:
        tr, lo = j["train"], j["lora"]
        spec = TrainSpec(lo["r"], lo["alpha"], lo["targets"], tr["lr"], tr["epochs"], tr["batch_size"], tr["max_len"],
                         tr["seed"])
        sync()
        t1 = time.time()
        st = JobState(j["job_id"], spec, [encode(x, fit.tok, tr["max_len"]) for x in j["examples"]], model, args.device)
        while not st.finished:
            eng.step([st])
        sync()
        dt = time.time() - t1
        d = os.path.join(out_root, j["job_id"])
        os.makedirs(d)
        import io
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(adapter_tar(st.lora, S.MODEL))) as tf:
            tf.extractall(d, filter="data")
        items.append({"key": j["job_id"], "dir": d, "val": j["val"], "max_len": tr["max_len"]})
        rows.append({"job": j["job_id"], "n": len(j["examples"]), "r": lo["r"], "targets": len(lo["targets"]),
                     "bs": tr["batch_size"], "max_len": tr["max_len"], "epochs": tr["epochs"], "steps": st.total_steps,
                     "ours_s": round(dt, 1), "ref_train_s": ref["jobs"][j["job_id"]]["t_train_s"],
                     "final_scale": st.loss_scale, "last_loss": round(st.last_loss, 4)})
        print(rows[-1], flush=True)
    if cuda:
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    del eng, model
    torch.cuda.empty_cache()

    p = os.path.join(out_root, "eval.json")
    proc = mp.get_context("spawn").Process(target=S.eval_worker, args=(1 if torch.cuda.device_count() > 1 else 0, items, model_path, p))
    proc.start()
    proc.join()
    ev = json.load(open(p))
    deltas = []
    print("\n| job | steps | ours s | ref s | loss | ref mean | Δ |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        rj = ref["jobs"][r["job"]]
        ref_mean = sum(rj["loss_seeds"]) / len(rj["loss_seeds"])
        e = ev.get(r["job"], {})
        if "loss" not in e:
            print(r["job"], "EVAL ERROR", e.get("error"))
            continue
        d = e["loss"] - ref_mean
        deltas.append(d)
        print(f"| {r['job']} | {r['steps']} | {r['ours_s']} | {r['ref_train_s']} | {e['loss']:.4f} | {ref_mean:.4f} | "
              f"{d:+.4f} |")
    if deltas:
        print(f"\nmean Δ {sum(deltas) / len(deltas):+.4f} (gate +0.01), max Δ {max(deltas):+.4f} (gate +0.10)")


if __name__ == "__main__":
    main()
