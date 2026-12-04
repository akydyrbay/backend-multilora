# Hypothesis table

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Our own trainer (routed LoRA on HF modules, fp16 base, fp32 masters, per-job loss scale) matches the baseline's quality | `tools/check_single_job.py` on Kaggle T4: 7 open-seed jobs (steady, burst, hetero r4/r32 at 1024 tokens, tiny bs 1) trained one at a time, scored with the harness's `eval_worker` | Mean Δ −0.0002, max Δ +0.0088 (gates +0.01 / +0.10); train time 0.59–0.83× the baseline's; peak 9.83 GB | Confirmed |
