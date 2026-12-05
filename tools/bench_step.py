"""Dev tool (Kaggle, GPU): time shared training steps of the engine on synthetic jobs (random tokens, realistic
shapes) and optionally print the top CUDA kernels. Not part of the service.

    python tools/bench_step.py [--device cuda:0] [--profile] [--gather-mb 0,6,100000]

--gather-mb runs every case once per value of the batched-LoRA limit (SOUP_LORA_GATHER_MB): 0 = always the per-job
loop, a huge value = always the gather-bmm. Use it to pick the default.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# name: list of (n_jobs, rows per step, row length, r, targets)
CASES = {
    "steady 1 job 8x300 r16": [(1, 8, 300, 16, ALL)],
    "steady 2 jobs 8x250 r16": [(2, 8, 250, 16, ALL)],
    "tiny 1 job 1x130 r16": [(1, 1, 130, 16, ALL)],
    "tiny 4 jobs 1x130 r16": [(4, 1, 130, 16, ALL)],
    "tiny 16 jobs 2x130 r8/16": [(8, 2, 130, 8, ALL), (8, 2, 130, 16, ALL)],
    "hetero 1 job 2x1024 r64": [(1, 2, 1024, 64, ALL)],
    "tiny 8 jobs 4x130 r64 all": [(8, 4, 130, 64, ALL)],
    "tiny 16 jobs 2x130 r4/r64 mix": [(8, 2, 130, 4, ALL), (8, 2, 130, 64, ALL)],
    "hetero mix 3 jobs": [(1, 2, 1024, 32, ["q_proj", "v_proj"]), (1, 16, 128, 4, ALL[:4]), (1, 4, 512, 64, ALL)],
}


def make_jobs(model, device, spec_rows, seed=0):
    from service.engine.data import Encoded
    from service.engine.step import JobState, TrainSpec

    rng = random.Random(seed)
    jobs = []
    for n_jobs, rows, length, r, targets in spec_rows:
        for _ in range(n_jobs):
            exs = []
            for _ in range(rows * 30):
                L = max(16, int(length * rng.uniform(0.7, 1.0)))
                ids = [rng.randrange(1000, 150000) for _ in range(L)]
                labels = [-100] * (L * 2 // 5) + ids[L * 2 // 5:]
                exs.append(Encoded(ids, labels, sum(1 for x in labels[1:] if x != -100)))
            spec = TrainSpec(r=r, alpha=2 * r, targets=targets, lr=1e-4, epochs=1, batch_size=rows, max_len=4096,
                             seed=rng.randrange(1 << 30))
            jobs.append(JobState(f"j{len(jobs)}", spec, exs, model, device))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--micro-tokens", type=int, default=4096)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--gather-mb", default="", help="comma-separated SOUP_LORA_GATHER_MB values to compare")
    args = ap.parse_args()
    import torch

    from service.engine import lora as lora_mod
    from service.engine.model import load_base
    from service.engine.step import Engine

    model, ctx = load_base(args.device)
    eng = Engine(model, ctx, args.device, micro_tokens=args.micro_tokens)
    cuda = args.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    peak = (lambda: torch.cuda.max_memory_allocated() / 2**30) if cuda else (lambda: 0.0)
    print(f"| case | gather MB | s/step | tokens/step | padding % | tok/s | peak GB |\n|---|---|---|---|---|---|---|",
          flush=True)
    limits = [float(x) for x in args.gather_mb.split(",") if x] or [lora_mod.GATHER_BYTES / 2**20]
    cases = [(n, c) for n, c in CASES.items() if not args.only or args.only in n]
    for (name, spec_rows), mb in [(case, mb) for case in cases for mb in limits]:
        lora_mod.GATHER_BYTES = int(mb * 2**20)
        jobs = None
        try:
            jobs = make_jobs(model, args.device, spec_rows)
            for _ in range(2):  # warm-up
                eng.step(jobs)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            sync()
            t0 = time.time()
            tokens = padded = 0
            for _ in range(args.steps):
                rows = [(k, e) for k, j in enumerate(jobs) for e in j.remaining_rows()]
                tokens += sum(len(e.ids) for _, e in rows)
                padded += sum(len(m) * max(len(e.ids) for _, e in m) for m in eng._micro_batches(rows))
                eng.step(jobs)
            sync()
            dt = (time.time() - t0) / args.steps
            print(f"| {name} | {mb:g} | {dt:.3f} | {tokens // args.steps} | {100 * (padded - tokens) / padded:.0f} | "
                  f"{tokens / args.steps / dt:.0f} | {peak():.2f} |", flush=True)
            if args.profile:
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    eng.step(jobs)
                    sync()
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12), flush=True)
        except torch.OutOfMemoryError:  # report it and go on with the next case
            print(f"| {name} | {mb:g} | OOM | | | | |", flush=True)
        finally:
            del jobs
            if cuda:
                torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
