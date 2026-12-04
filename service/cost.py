"""Service-side estimate of a job's baseline training time (for the deadline field and scheduling priority).
The harness computes real deadlines itself; this only has to rank jobs sensibly. Calibrated in Phase 4.
"""

from __future__ import annotations

BATCH_WINDOW_S = 360.0
FAST_MIN_S, FAST_X = 60.0, 3.0


def est_baseline_s(total_tokens: int, total_steps: int) -> float:
    # rough T4 baseline: about 2500 trained tokens/s plus a per-step overhead
    return 1.0 + total_tokens / 2500.0 + 0.05 * total_steps


def deadline_after_s(tier: str, est_s: float) -> float:
    return max(FAST_MIN_S, FAST_X * est_s) if tier == "fast" else BATCH_WINDOW_S
