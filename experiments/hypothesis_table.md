# Hypothesis table

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Our own trainer (routed LoRA on HF modules, fp16 base, fp32 masters, per-job loss scale) matches the baseline's quality | `tools/check_single_job.py` on Kaggle T4: 7 open-seed jobs (steady, burst, hetero r4/r32 at 1024 tokens, tiny bs 1) trained one at a time, scored with the harness's `eval_worker` | Mean Δ −0.0002, max Δ +0.0088 (gates +0.01 / +0.10); train time 0.59–0.83× the baseline's; peak 9.83 GB | Confirmed |
| 2 | A job trained in shared steps beside other jobs (different r, targets, bs, lengths, step indices) gets exactly the same weights as alone | `tests/test_shared_step.py`, CPU fp32 tiny Qwen3: 3 jobs alone vs shared; jobs offset by 2 steps; garbage neighbour; forced overflow in one job. Injected bugs (global token normalisation, wrong row routing) checked to make the tests fail | Max param Δ < 1e-5 in all cases; garbage neighbour Δ < 1e-6; an overflow redo pass contains only the overflowed job | Confirmed |
