"""Dev tool (local, no GPU): where each scenario's score goes, from a harness run's drive.json.

GPU-hours = 2 x (last finish - first arrival), so a scenario's makespan can never be shorter than its last arrival.
For each scenario this prints the makespan split into arrival span + tail, the jobs that finished last, the jobs
that missed their SLA, and the workers' final stats (OOMs, offloads).

    python tools/analyze_drive.py <stand-out>/drive/drive.json <harness-kit>/reference.json
"""

from __future__ import annotations

import json
import sys

FAST_MIN_S, FAST_X, BATCH_WINDOW_S = 60.0, 3.0, 360.0


def main(drive_path: str, ref_path: str) -> None:
    drive, ref = json.load(open(drive_path)), json.load(open(ref_path))
    for name, sc in drive["scenarios"].items():
        jobs, m, rm = sc["jobs"], sc["metrics"], sc["reference_metrics"]
        T = {k: ref["jobs"][k]["t_train_s"] for k in jobs}
        first = min(j["arrival_s"] for j in jobs.values())
        last_arr = max(j["arrival_s"] for j in jobs.values())
        span = last_arr - first
        print(f"\n## {name}: ratio {m['ratio_vs_reference']}  in SLA {m['in_sla']}/{m['n_jobs']}  "
              f"makespan {m['makespan_s']} s = arrivals {span:.0f} s + tail {m['makespan_s'] - span:.0f} s  "
              f"(reference makespan {rm['makespan_s']} s)")
        best = m["n_jobs"] / (2 * (span + 5) / 3600) / rm["in_sla_per_gpu_hour"]
        print(f"   ceiling if all in SLA and a 5 s tail: ratio {best:.3f}")

        def deadline(k, j):
            return j["arrival_s"] + (max(FAST_MIN_S, FAST_X * T[k]) if j["tier"] == "fast" else BATCH_WINDOW_S)

        rows = []
        for k, j in jobs.items():
            fin = j.get("finish_s")
            rows.append((fin if fin is not None else float("inf"), k, j))
        print("   last to finish: tier, arrival, finish, took, ref t_train, deadline slack")
        for fin, k, j in sorted(rows, reverse=True)[:6]:
            print(f"     {j['tier']:5} arr {j['arrival_s']:6.1f}  fin {fin:6.1f}  took {fin - j['arrival_s']:5.1f}  "
                  f"ref {T[k]:5.1f}  slack {deadline(k, j) - fin:6.1f}")
        missed = [(fin - deadline(k, j), k, j) for fin, k, j in rows if fin > deadline(k, j)]
        if missed:
            print("   missed SLA: tier, arrival, late by, ref t_train")
            for late, k, j in sorted(missed, reverse=True):
                print(f"     {j['tier']:5} arr {j['arrival_s']:6.1f}  late {late:6.1f}  ref {T[k]:5.1f}")
    st = drive.get("stats") or {}
    workers = (st.get("backend") or {}).get("workers") or {}
    for w, s in sorted(workers.items()):
        keys = ("steps", "tokens", "busy_s", "micro_tokens", "ooms", "offloads", "offloaded", "peak_gb")
        print(f"\nworker {w}: " + ", ".join(f"{k} {s[k]}" for k in keys if k in s))


if __name__ == "__main__":
    main(*sys.argv[1:3])
