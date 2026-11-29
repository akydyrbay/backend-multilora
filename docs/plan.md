# Cheap Fine-Tuning of Many LoRAs on One Model

> Task: build a backend service that trains many users' LoRA adapters on one frozen
> Qwen3-0.6B, sharing batches across adapters, and beat the baseline by ≥1.2× in
> on-time jobs per GPU-hour. Deadline: 6 Dec 2026, 21:00 UTC+5.

## 0. Guiding principles

1. **Correctness before speed.** A correct single-adapter trainer that matches
   `soup_cli` is the foundation. Shared batching is an optimization layered on top.
2. **Every change is gated by a test.** No optimization ships without a before/after
   measurement (quality loss shift + throughput + isolation).
3. **The harness is the source of truth.** Local tests are proxies; `run_stand.sh`
   is the real gate.
4. **Pin everything.** Deps, model revision, dataset revision, git commit.
5. **Reproducible from a clean Kaggle 2×T4** with `bash run.sh` in ≤5 min, no
   network after readiness.

## 1. Repository layout
```text
solution/
├── run.sh # entrypoint: install deps (pinned), launch service
├── requirements.txt # exact pins (no ranges)
├── PLAN.md # this file
├── README.md # how to run, architecture summary
├── LICENSES.md # third-party code + licences
├── service/
│ ├── main.py # FastAPI app, startup/shutdown
│ ├── api.py # 4 endpoints + auth + tar export
│ ├── schemas.py # job request/response validation (pydantic)
│ ├── store.py # job state, tokens, adapter blobs, locking
│ ├── scheduler.py # two-tier scheduler, deadlines, preemption
│ ├── engine/
│ │ ├── model.py # load base Qwen3-0.6B fp16, freeze, warmup
│ │ ├── data.py # Alpaca → chat template, loss mask (match soup_cli)
│ │ ├── lora.py # build PEFT adapter per job, init, move
│ │ ├── step.py # one optimizer step, grad accum, per-adapter clip
│ │ ├── batch.py # packing, per-adapter routing in shared pass
│ │ ├── memory.py # offload, checkpointing, adapter pool
│ │ └── optim.py # AdamW exact config, fused/foreach allowed
│ └── utils/
│ ├── logging.py
│ └── timing.py
├── tests/
│ ├── test_format_parity.py # mask/loss parity vs soup_cli on fixed examples
│ ├── test_step_semantics.py # steps count, remainder, grad accum equivalence
│ ├── test_single_job_quality.py
│ ├── test_shared_batch_quality.py
│ ├── test_isolation.py # canary, garbage neighbour, access 404
│ └── test_api.py
├── experiments/ # hypothesis table evidence (numbers, plots)
│ └── hypothesis_table.md
└── notebooks/
└── submission.ipynb # builds solution, runs harness, keeps output
```
## 2. Environment & dependency pinning

The Kaggle image ships `torchao 0.10`, which breaks current PEFT. Pin explicitly.
**requirements.txt (example — verify versions on the Kaggle image first)**


**run.sh responsibilities:**
- `pip install -r requirements.txt` (or from a local wheel cache if pre-downloaded).
- Download base model + dataset **now** (network is allowed until ready).
- Launch `uvicorn service.main:app --host 127.0.0.1 --port 8000`.
- Block until `GET /v1/stats` returns 200, **then** mark ready.
- Warm up: one dummy forward/backward per (targets-set) shape; `torch.compile`
  on the shared step before readiness.

**Gate:** `bash run.sh` on a clean 2×T4 → `/v1/stats` 200 within 5 min, no network after.

---

## 3. Phases

### Phase 1 — Correct single-adapter trainer (baseline parity)
**Goal:** match `soup_cli` exactly on one job. No batching, no API yet.

- [ ] Load Qwen3-0.6B fp16, freeze all base params, `.eval()` for base, `.train()` for LoRA.
- [ ] `data.py`: Alpaca `{instruction, input, output}` → chat template → tokenize.
  - Match `soup_cli.data.formats` exactly (user = instruction + "\n" + input).
  - Match `build_assistant_only_labels` (assistant role header, empty
    `<think></think>`, answer text, `<|im_end|>`).
- [ ] Loss = mean over all answer tokens in the step. Verify mask byte-for-byte.
- [ ] Step semantics: `ceil(n/bs) × epochs` steps; last step takes remainder.
- [ ] AdamW(betas=(0.9,0.999), eps=1e-8, wd=0.01), grad-clip 1.0 per adapter,
  constant lr, LoRA dropout 0, PEFT default init (A Kaiming, B zeros).
- [ ] Export `adapter_config.json` + `adapter_model.safetensors`; verify
  `PeftModel.from_pretrained` loads unchanged.
- [ ] **Test gate:** `test_format_parity.py` (token-level mask equality on ≥50
  examples), `test_step_semantics.py` (grad-accum equivalence: accumulate 2×bs/2
  equals one bs step within 1e-5), `test_single_job_quality.py` (mean loss shift
  vs baseline ≤ +0.01 on a fixed job; use `stand_quality.py` locally).

**Done when:** one job trains, exports a loadable adapter, and its quality matches
the baseline within +0.01 on open-seed examples.

---

### Phase 2 — API + persistence
**Goal:** all four endpoints, auth, tar export, correct 404/409/400 semantics.

- [ ] `POST /v1/jobs`: validate body (r 4–64, alpha 2r, targets, lr 1e-4–2e-4,
  epochs 1–2, bs 1–16, max_len 128–1024, seed int, 32–320 examples). Invalid → 400.
  - Assign service `job_id` (may differ from request). Duplicate request `job_id`
    → **not** 400 (return new job, or idempotent — must not reveal existence).
  - Return `{job_id, token, tier, deadline}`. Token is per-job bearer.
- [ ] `GET /v1/jobs/{id}`: `Authorization: Bearer <token>`. Wrong/missing/other
  token → **404** (same as nonexistent). Return `{status, done_steps,
  total_steps, loss, done_at}`.
- [ ] `GET /v1/jobs/{id}/adapter`: same token rule → 404. Not ready → **409**.
  Ready → tar with **exactly** `adapter_config.json` + `adapter_model.safetensors`
  at root, no dirs, no `README.md`.
- [ ] `GET /v1/stats`: free-form JSON (jobs by tier, done, failed, queue depth,
  GPU util, adapter pool size, throughput).
- [ ] `store.py`: thread-safe job table, per-job state machine
  (`queued→running→done|failed`), adapter blob store (disk in `/tmp`, mmap-able).
- [ ] **Test gate:** `test_api.py` — 400 on invalid, 404 on bad token (assert
  identical body/status to nonexistent), 409 before ready, tar contents exact,
  concurrent requests don't race.

**Done when:** endpoints behave per spec under concurrency; tar is byte-valid.

---

### Phase 3 — Shared multi-adapter batching (the core)
**Goal:** one optimizer step trains multiple adapters over one base forward/backward,
with **correct per-adapter gradients and no cross-contamination**.

- [ ] `lora.py`: build per-job LoRA modules (r, targets), register into the base
  model via PEFT, but **route** each example to its own adapter's A/B matrices.
- [ ] `batch.py`: packed batch layout:
  - Concatenate examples from N jobs into one sequence pack (with varlen offsets).
  - Per-token map: `example → adapter_id` (for routing) and
    `token → loss_mask` (assistant-only).
  - Forward: base runs once; LoRA delta computed per example via the routed
    A/B (Punica/S-LoRA style segmented matmul — implement in plain PyTorch first,
    optimize later).
  - Backward: gradients accumulate into each adapter's `.grad`; **assert**
    per-adapter grad equals the grad of that adapter trained alone (within 1e-4).
- [ ] `optim.py`: per-adapter AdamW state (fp32), per-adapter grad-clip 1.0 applied
  **before** the shared `optimizer.step()`.
- [ ] Loss: sum of per-example masked losses / total answer tokens in the step
  (verify this matches per-adapter step-loss means — different grouping, same result
  only if you normalize correctly; **test explicitly**).
- [ ] **Test gate:** `test_shared_batch_quality.py` — train 4 adapters in one
  batch vs 4 adapters sequentially; assert each adapter's final loss on validation
  ≤ sequential + 0.005 and per-adapter grad parity ≤ 1e-4.
- [ ] **Isolation gate:** `test_isolation.py::canary` — adapter A learns the
  canary (loss drop >1.0 vs base); neighbours' canary loss within 0.03 of a
  no-canary run.

**Done when:** shared batch produces gradients bit-comparable (within tolerance) to
independent training, and isolation checks pass.

> **Risk:** this is the hardest phase. Budget 2–3 days. If segmented matmul is too
> slow, fall back to "group by adapter, loop adapters per step over the shared
> base backward" (still one base load, still fewer launches) before optimizing.

---

### Phase 4 — Two-tier scheduler
**Goal:** fast jobs never wait behind batch jobs; batch jobs fill idle time and
fit 6-min windows; deadlines respected.

- [ ] `scheduler.py`:
  - Two queues: `fast` (priority) and `batch` (fill).
  - Deadline tracking: fast = `max(60s, 3× baseline)` (harness supplies; service
    estimates), batch = arrival + 6 min.
  - Preemption: a fast job arriving pauses the lowest-priority batch job; the
    paused adapter keeps its state (steps done, optimizer state, RNG) so it
    resumes exactly — **critical for quality parity**.
  - Admission control: only run what fits in memory (see Phase 5).
  - Both GPUs: split the shared batch across GPUs or run independent schedulers
    per GPU with a global fast-first policy.
- [ ] `deadline` in response: service's own estimate (unix seconds). Harness
  ignores it; still fill it sensibly for the report.
- [ ] **Test gate:** `test_scheduler.py` — synthetic arrivals; assert fast p95
  slowdown low, batch jobs fit window under burst, preemption resumes correctly
  (final loss within noise of non-preempted run).

**Done when:** Burst scenario's fast jobs are not delayed by batch; batch jobs
fit the 6-min window; preempted adapters lose no quality.

---

### Phase 5 — Memory management
**Goal:** fit base (fp16) + N active adapters' fp32 optimizer state + packed
activations + logits in 15 GB/GPU.

- [ ] `memory.py`:
  - Adapter pool: keep K adapters hot (weights + AdamW m/v in fp32 on GPU);
    offload cold ones to 30 GB RAM; keep step counters so resume is exact.
  - Activation memory: gradient checkpointing on the base; pack variable-length
    sequences with varlen attention; cap `max_len` per batch via dynamic batching.
  - Logits: compute loss in chunks; never materialize full [bs, seq, vocab].
  - `torch.cuda.memory_stats` instrumentation in `/v1/stats`.
- [ ] Tune K empirically per target-set size (q,v vs all-linear differ a lot).
- [ ] **Test gate:** Mixed scenario (max_len up to 1024, r up to 64) runs without
  OOM; `test_memory.py` asserts peak ≤ 14 GB/GPU under worst-case batch.

**Done when:** Mixed and Burst scenarios run OOM-free with margin.

---

### Phase 6 — Quality & isolation hardening
**Goal:** clear the two thresholds with margin.

- [ ] Run `stand_quality.py` on all four scenarios (open seed). Target: mean shift
  ≤ +0.005 (half the +0.01 limit) and per-adapter ≤ +0.05 (half of +0.10).
- [ ] fp16 stability: check for NaN/inf in adapter grads; add loss-scaling only if
  required (must not change final gradient semantics — verify). Constant lr, so
  no scheduler state.
- [ ] Order handling: your example order may differ from baseline; verify it
  doesn't systematically hurt quality (test 2–3 orders on a fixed job).
- [ ] `test_isolation.py`:
  - **Canary:** neighbours within 0.03.
  - **Garbage neighbour:** P's validation loss changes ≤ 0.03 when neighbour's
    examples replaced by random tokens (run 2 rounds of 5–6 batch jobs).
  - **Access:** wrong/missing/other token → 404 identical to nonexistent.
- [ ] **Test gate:** all three isolation checks + quality both conditions pass on
  open seed with margin.

**Done when:** quality + isolation pass with margin, not on the edge.

---

### Phase 7 — Harness integration & tuning
**Goal:** `run_stand.sh` completes, score ≥ 1.2, no requirement failures.

- [ ] Wire `run.sh` to be harness-friendly: clean start, ready in ≤5 min, no network
  after `/v1/stats` 200.
- [ ] Run the full harness: `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`.
- [ ] Read `score.json`, `reference.json`; inspect per-scenario `r_s`.
- [ ] Iterate: the metric is the **product of 4 scenario ratios** — a weak scenario
  (usually Tiny or Burst) dominates the geometric mean. Tune shared-batch size and
  scheduling for the weakest scenario first.
- [ ] Tie-break: minimize fast p95 slowdown across scenarios (`tiebreak_fast_p95`).
- [ ] **Test gate:** full harness run passes (score ≥ 1.2, quality + isolation OK,
  every job delivers an adapter). Keep the results folder.

**Done when:** harness passes on open seed, results saved.

---

### Phase 8 — Submission packaging
- [ ] `notebooks/submission.ipynb`:
  - GPU T4 ×2, internet on.
  - Input: harness kit dataset (linked on competition page).
  - Step 1: clone repo at pinned commit (or inline code) → `/kaggle/working/solution`.
  - Step 2: `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`.
  - Step 3: keep `/kaggle/working/stand-out` in output.
- [ ] **Writeup** on competition page:
  - Architecture: shared batch, routing, scheduler, memory, isolation.
  - **Hypothesis table** (see below) — rejected rows included.
  - Links + licences of third-party code (PEFT, Punica/S-LoRA ideas, soup_cli).
- [ ] Save the notebook version **before** the deadline (latest saved version counts).
- [ ] Tag repo `v1.0-submit`; record the commit SHA in the notebook + writeup.

---

## 4. Hypothesis table (draft — fill with real numbers)

| # | Hypothesis | How tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Shared step of N adapters matches N independent steps within 1e-4 grad | grad parity test, N=4 | TODO | TODO |
| 2 | Packing variable-length examples improves throughput vs padding | Steady scenario, tokens/s | TODO | TODO |
| 3 | Fast-first preemption keeps fast p95 ≤ 2× baseline | Burst scenario | TODO | TODO |
| 4 | Offloading cold adapters to RAM keeps peak GPU ≤ 14 GB | Mixed worst-case batch | TODO | TODO |
| 5 | Gradient checkpointing costs <20% throughput but saves >30% activation | Mixed, tokens/s + mem | TODO | TODO |
| 6 | fp16 with constant lr needs no loss scaling (no NaN) | 100 adapter runs, NaN count | TODO | TODO |
| 7 | Order noise within epoch stays under +0.01 quality shift | 3 orders × fixed job | TODO | TODO |
| 8 | Segmented matmul routing beats loop-over-adapters by >1.5× | Batch step wall time | TODO | TODO |

---

## 5. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| Shared-batch gradient parity fails silently | High | Per-adapter grad parity test (Phase 3 gate) is non-negotiable |
| Memory OOM on Mixed (max_len 1024, r 64) | Medium | Dynamic batching + checkpointing + adapter pool cap; test worst case early |
| fp16 NaN in some adapters | Medium | Per-adapter grad NaN check; loss scaling only if proven not to change semantics |
| Preemption changes final loss | Medium | Resume exactly: step counter, optimizer state, RNG; test parity |
| Quality shift > +0.01 | Medium | Match soup_cli mask byte-for-byte first; tune order only after |
| Startup > 5 min on clean image | Low | Pre-download weights/dataset in run.sh; warmup before ready |
| torchao/PEFT incompatibility | Known | Pin peft to a torchao-0.10-compatible version; verify in clean env |
| Tar includes README.md | Low | Strip after `save_pretrained`; assert exact 2-file tar in test |
| Deadline field misused | Low | Harness ignores it; fill estimate, don't rely on it |

---

## 6. Definition of done (checklist)

- [ ] `bash run.sh` on clean 2×T4 → `/v1/stats` 200 in ≤5 min, no network after.
- [ ] 4 endpoints exactly as spec; 400/404/409 semantics correct and non-leaking.
- [ ] Tar contains exactly `adapter_config.json` + `adapter_model.safetensors`.
- [ ] Every job trains from scratch, delivers a loadable adapter (no failed jobs).
- [ ] Quality: scenario mean shift ≤ +0.01, per-adapter ≤ +0.10 (target half).
- [ ] Isolation: canary ≤0.03, garbage-neighbour ≤0.03, access 404.
- [ ] Harness score ≥ 1.2 on open seed; results folder retained.
- [ ] Notebook reproducible with no manual steps; pinned commit recorded.
- [ ] Writeup + hypothesis table + licences published before deadline.

---

## 7. Suggested day-by-day (7-day window)

| Day | Focus |
|---|---|
| 1 | Phase 0–1: scaffold, deps, single-adapter parity, format mask |
| 2 | Phase 2: API + tests; begin Phase 3 design |
| 3–4 | Phase 3: shared batch + grad parity + isolation canary |
| 4–5 | Phase 4: scheduler + preemption parity; Phase 5 start |
| 5 | Phase 5: memory, Mixed/Burst OOM-free |
| 6 | Phase 6: quality/isolation margin; Phase 7 first full harness |
| 7 | Phase 7 tuning to ≥1.2; Phase 8 packaging + writeup; save notebook |

