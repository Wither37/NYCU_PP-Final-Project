# Experiment results log

Running record of every measurement campaign, newest first. Updated whenever
new experiments finish. Raw reports stay in `results/<campaign>/` (git-ignored);
tables here are generated, not typed:

```bash
python3 scripts/results_table.py results/<campaign> [--k K]
```

The script takes, per configuration, the median over repetitions of each run's
median S time (iterations 2..30, ms), and drops any run that started with GPU
utilization >= 10%.

**Every session reads this file first and adds to it after every
measurement**, including runs it discarded and why. Several Claude sessions on
different cplab machines share this NFS working tree (and its `build/`,
`bin/`), so: name the host (`hostname -f`) and GPU index of every campaign,
the build (commit + `git diff HEAD | sha1sum`), and the foreign GPU load seen
before each run; re-read the file right before editing it; edit sections in
place, never regenerate the whole file from memory.

**Status labels:** *final*: may be quoted in the report. *dev*: development
numbers, not for the report. *in progress*: campaign still running, numbers
will change.

**Units:** S time = time to compute `S` (n x k) in one iteration, median, ms.
TFLOP/s for S3 counts `2 n^2 d` flops per iteration (full square, no symmetry
credit).

---

## 2026-12-05 — S3 v1/v2 `ncu` counters on the 4070 Ti (WSL) — *dev*

**Setup.** Team member's desktop `DESKTOP-RTGAENL` (Windows, WSL2), GPU 0 =
RTX 4070 Ti (cc 8.9, 12 GB, 48 MB L2), driver 621.35. Commit `3e660e2`,
clean tree (`git diff HEAD | sha1sum` = `da39a3ee5e6b`). **Different
compiler from gpu3/gpu7:** NVIDIA HPC SDK 26.5's CUDA 13.2 nvcc,
`make ARCH=89`, into the local `bin/` (not the NFS tree). `bin/test_kkm`:
5112 checks, 0 failed. Nsight Compute 2026.1.0; counter access works under
WSL. Foreign load: the Windows desktop, **4%** GPU utilization when idle,
4–5% before every timing run. Raw data: `results/ncu_4070ti/` (`*.ncu-rep`,
CSV exports, `stalls.txt`), `results/4070ti_s3_timing/`.

Profile: n=40000, k=10, first launch of `s3_(big|sorted)` (iteration 1),
sections SpeedOfLight, MemoryWorkloadAnalysis, WarpStateStats, Occupancy,
LaunchStats. Timings: separate `kkm` runs without the profiler, `--iters 8`,
1 rep, 3 s idle gap before each.

| | v1 d128 | v1 d512 | v1 d1024 | v1 d2048 | v2 d128 | v2 d512 | v2 d1024 | v2 d2048 |
|---|---|---|---|---|---|---|---|---|
| S time, `kkm` (ms) | 34.6 | 143.1 | 448.2 | 1017.6 | 20.4 | 81.6 | 484.0 | 1039.2 |
| TFLOP/s | 11.8 | 11.4 | 7.3 | 6.6 | 20.1 | 20.1 | 6.8 | 6.3 |
| L2 hit rate | 100% | 98.3% | 57.8% | 48.4% | 98.5% | 97.7% | 49.1% | 47.2% |
| DRAM throughput | 1.8% | 6.2% | 44.2% | 48.9% | 1.7% | 4.7% | 26.1% | 25.2% |
| FMA pipe active | 37.6% | 34.5% | 22.6% | 20.0% | 57.9% | 55.3% | 18.7% | 17.0% |
| top stall (per issue) | not_sel 2.8 | not_sel 2.8 | long_sb 10.3 | long_sb 11.4 | not_sel 2.1 | not_sel 2.1 | long_sb 8.9 | long_sb 9.5 |
| barrier stall | — | 1.06 | 3.19 | 5.28 | — | — | 4.24 | 5.53 |
| achieved occupancy | 60% | 60% | 62% | 61% | 33% | 33% | 33% | 33% |

Static per kernel: v1 64 regs/thread, 8.3 KB smem, 4 blocks/SM (register
limited), 8 warps/scheduler; v2 127 regs/thread, 16.9 KB smem, 2 blocks/SM
(register limited), 4 warps/scheduler. Register spilling was not checked.

**Findings.**
- **The high-d cliff is reproduced on a third GPU and is a memory-latency
  cliff.** Between d=512 and d=1024, L2 hit rate falls from ~98% to ~50% for
  both variants, DRAM traffic appears, and the dominant stall switches from
  `not_selected` (issue-bound, healthy) to `long_scoreboard` (waiting on
  global loads), plus growing `barrier` stalls (warps waiting at
  `__syncthreads` for the slowest warp's load). DRAM is **not** saturated
  (25–49%), so the kernels are latency-bound, not bandwidth-bound.
- **Why v2 loses its lead at high d:** with 4 warps/scheduler (33%
  occupancy, register-limited) v2 has half the warps of v1 to hide DRAM
  latency, and reaches only ~25% DRAM throughput against v1's ~49%. While
  data is in L2 its larger tile wins (58% FMA vs 38%); once it is not, v1's
  occupancy wins slightly (448 vs 484 ms at d=1024).
- **The working-set arithmetic fits the cliff on both GPUs measured so far**
  (derived, not measured): resident row tiles = SMs x blocks/SM x rows x d x
  4 B. On the 4070 Ti (60 SMs, 48 MB L2), v2 = 60·2·128 rows and v1 = 60·4·64
  rows, the same 15,360 rows for both: 31 MB at d=512 (fits), 63 MB at
  d=1024 (does not). On the 4090 (128 SMs, 72 MB L2), v2 at d=512 is
  128·2·128·512·4 B = 64 MB, right at the edge; d>=1024 is 128 MB, over at
  every n, matching the 4090's d>=1024 slowdown. The model has no n in it,
  so it does **not** explain why the 4090's d=512 step appears only at
  n>=112k (column-tile traffic pushing an at-the-edge set over is a guess).
  It is the gpu8 hypothesis (c) mechanism (resident row tiles filling L2);
  the split didn't help because it changes P, not the resident set.
- **Prediction for the A6000 (unverified):** 84 SMs, 6 MB L2; with v2's
  21,504 resident rows the row tiles alone exceed 6 MB at d >= ~70. If
  L2 capacity is the mechanism, the A6000 cliff sits near d ≈ 70, close to
  the `d < 57` S3-vs-in-memory crossover the proposal relies on. Measure on
  gpu7 before stating it.
- Fix direction (unchanged, now backed by counters): cut the L2 working set
  by tiling d (each block streams a d-slice and accumulates partial dot
  products), or schedule blocks so concurrently resident blocks share row
  tiles; and/or raise v2's occupancy (fewer registers) to hide the DRAM
  latency that remains.
- `ncu` durations are 1–11% above the `kkm` S times (SM clock under `ncu`
  2.3–2.4 GHz); quote `kkm` timings only.

---

## 2026-12-05 — Smoke sweep (pipeline check) — *done, functional only*

gpu3, GPU 1, same binary as below. `python3 scripts/sweep.py
experiments/smoke.json` → `results/smoke/` (30 runs: cpu, inmem, s1, s2, s3
x n in {2000, 4000, 8000} x 2 reps, d=16, k=10, `--budget-gb 0.25`,
`--host-budget-gb 2`, `--tile 1024`).

- 28 ok, 2 over budget: inmem at n=8000 (needs 4n^2 = 244 MiB > 230 MiB
  usable), as expected.
- `collect.py` → `results/smoke/runs.csv`, 30 rows. 5 runs flagged
  contended: another user (`billhp`) started a 20.9 GB job on GPU 1 during
  the sweep. Timings are irrelevant here; do not quote them.
- Final objective of every ok run vs the CPU reference: max relative
  difference 1.9e-8 (n=2000), 2.1e-8 (4000), 2.3e-9 (8000).
- `plot.py` works: the system python3 on gpu3 has no matplotlib, so use the
  conda env `kkm` (conda-forge only, python 3.12, matplotlib 3.11.2):
  `/home_nfs/yclai/miniconda3/envs/kkm/bin/python scripts/plot.py ...`.
  Smoke plot renders all 5 strategies, drops 4 contended rows, and marks
  "in-memory over budget" at n=8000. Whole pipeline sweep → collect → plot
  is now verified end to end.
- Note for the ablation: `runs.csv` carries `s3_variant`/`s3_split` only as
  `p_` columns when they are in the spec's grid or base, so put them there.

---

## 2026-12-05 — S3 high-d slowdown probes on the 4090 — *dev*

**Setup.** Same host, GPU, binary and runner as the large-n campaign below
(gpu3, GPU 1; `bin/kkm` built 17:11, unchanged through every run). Source
hash `git diff HEAD -- src tests scripts | sha1sum` = `96b59134e3a6`. k=10,
seed 1, `--iters 6` or `8` (S median over iterations 2..N), auto split unless
stated. Foreign utilization at the start of every run: **0%**. Raw data and
the runner (`guarded.sh`): `results/4090_s3_probe/`.

**Profiler counters are unavailable on gpu3**: `ncu` fails with
`ERR_NVGPUCTRPERM` (`RmProfilingAdminOnly: 1`, needs root). Everything below
is from timings and `nvidia-smi` only.

S time (ms) and S3 TFLOP/s (`2 n^2 d`):

| n | d | X size | v1 | v2 | v2 TFLOP/s | note |
|---|---|---|---|---|---|---|
| 96000 | 512 | 188 MiB | — | 239.8 | **39.4** | healthy |
| 112000 | 512 | 219 MiB | — | 651.1 | 19.7 | slow |
| 128000 | 512 | 250 MiB | — | 823.8 | 20.4 | slow |
| 144000 | 512 | 281 MiB | — | 1020.5 | 20.8 | slow |
| 160000 | 512 | 313 MiB | — | 1408.8 | 18.6 | `--s3-split 2`: no fix |
| 160000 | 512 | 313 MiB | — | 1349.3 | 19.4 | `--s3-split 4`: no fix |
| 160000 | 504 | 308 MiB | — | 1140.7 | 22.6 | not a power-of-2 effect |
| 160000 | 520 | 317 MiB | — | 1246.7 | 21.4 | |
| 160000 | 256 | 156 MiB | — | 331.2 | **39.6** | healthy |
| 240000 | 256 | 234 MiB | — | 738.0 | **40.0** | healthy, X > 219 MiB |
| 320000 | 128 | 156 MiB | — | 659.6 | **39.7** | healthy at large n |
| 160000 | 256 | | 539.0 (24.3 TF/s) | — | | v1 flat |
| 40000 | 1024 | | 259.0 | 211.2 | 15.5 | |
| 40000 | 2048 | | 537.4 | 448.1 | 14.6 | |
| 40000 | 3072 | | 823.3 | 721.3 | 13.6 | |
| 80000 | 1024 | | 886.0 | 886.6 | 14.8 | v1 = v2 to 0.1% |
| 80000 | 2048 | | 1967.1 | 2017.8 | 13.0 | v1 faster |

Clock/power during a full 30-iteration rerun at n=160k d=512 (`nvidia-smi`
every 200 ms, busy samples only): v2 1355.7 ms, SM clock p10/p50/p90 =
2340/2775/2775 MHz, power median 352 W (max 365, limit 450), SW power cap
(reason 0x4) in 42 of 204 samples; v1 1085.6 ms, SM clock median 2220 MHz,
power median 381 W, also shows 0x4.

**Findings.**
- The n=160k d=512 anomaly is not power or clocks: v2 runs at a *higher*
  clock and *lower* power than v1 and is still slower. High clock + low
  power while slow = stalled, most likely on memory.
- It is not the split (hypothesis (c) below): P=2 and P=4 stay slow.
- It is not X size alone (240k x 256 = 234 MiB is healthy) nor n alone
  (320k x 128 is healthy), nor a power-of-2 stride (d=504/520 also slow).
- v2 at d=512 drops from 39 to ~20 TFLOP/s between n=96k and n=112k, a step,
  not a gradual decline.
- **At d >= 1024 both variants fall to 12–15 TFLOP/s, at every n tried,
  including n=40k.** v1 and v2 converge (identical at 80k/1024), suggesting
  both are bound by the same memory traffic. v2's ~39 TFLOP/s holds only up
  to d=512 at moderate n. Likely mechanism (unverified without counters):
  the per-block row tile (128 x d x 4 B) and the column tiles stop fitting
  the 72 MB L2 as d grows, so operands come from DRAM on every tile pass.
- **Measured S2/S3 crossover on the 4090 lies between d=512 and d=1024**, at
  both n=40k (S2 146 ms vs v2 42.2 / 211.2 ms) and n=80k (S2 540 ms vs v2
  166.6 / 886.6 ms). This replaces the derived `d* ~ 1,650` above, which
  assumed the 39 TFLOP/s of d <= 512 holds at high d.
- Consequences: the `vs_d` spec runs d = 737–3072 at n=40k, which is
  entirely in the 13–15 TFLOP/s regime; the cost model's `F_eff` must be
  d-dependent. The A6000 has 6 MB of L2 (12x less than the 4090), so if the
  mechanism is L2 capacity the cliff should appear at much smaller d there.
  Measure before predicting.

---

## 2026-12-05 — Large n on the 4090 (S3 v1/v2 vs S2) — *dev, complete*

**Setup.**

| | |
|---|---|
| Machine | gpu3.cplab.cs.nycu.edu.tw, GPU 1 (RTX 4090, 24 GB, 450 W limit), driver 580.105.08 |
| Build | commit `70064f5` + uncommitted S3 v2 working tree (`git diff HEAD \| sha1sum` = `52672a40cd5a` when measured; that hash also covers CLAUDE.md, so it moved when CLAUDE.md was edited at 18:27; the binary is unchanged, source-only hash `96b59134e3a6`), nvcc 12.4, native sm_89 cubin |
| Workload | synthetic blobs, k=10 (10 centers), seed 1, 30 iterations, `--budget-gb 24` |
| Grid | n in {80000, 160000} x d in {4, 16, 50, 128, 512}; strategies inmem, s2, s3 v1, s3 v2 (auto split) |
| Reps | 3, interleaved; inmem once per config (exits over budget) |
| Contention | runner waits for 5 consecutive seconds below 10% before each run; foreign utilization at start of every run so far: **0%** (GPU 0 on this host ran another user's job at ~86% throughout, different card) |
| Raw data | `results/4090_largen/` (JSON + per-run log with pre/post utilization) |

**Results** (S time, ms; 3 reps, all 100 runs started at 0% foreign
utilization, 0 dropped):

| n | d | inmem | s2 | s3v1 | s3v2 | reps | s3v2 TFLOP/s |
|---|---|---|---|---|---|---|---|
| 80000 | 4 | over budget | 539.5 | 8.5 | 3.1 | 3 | 16.3 |
| 80000 | 16 | over budget | 540.0 | 8.7 | 5.6 | 3 | 36.9 |
| 80000 | 50 | over budget | 540.2 | 33.8 | 19.2 | 3 | 33.2 |
| 80000 | 128 | over budget | 540.0 | 67.5 | 41.2 | 3 | 39.8 |
| 80000 | 512 | over budget | 540.0 | 275.7 | 166.6 | 3 | 39.3 |
| 160000 | 4 | over budget | 2098.1 | 33.7 | 12.7 | 3 | 16.2 |
| 160000 | 16 | over budget | 2073.2 | 34.9 | 22.4 | 3 | 36.5 |
| 160000 | 50 | over budget | 2072.9 | 134.3 | 78.0 | 3 | 32.8 |
| 160000 | 128 | over budget | 2108.7 | 268.5 | 166.3 | 3 | 39.4 |
| 160000 | 512 | over budget | 2107.5 | 1083.0 | **1357.6** | 3 | **19.3** |

S2 setup (build K + fill pinned host buffer), median over 3 reps: ~7.2 s at
n=80k, 27.6–32.5 s at n=160k. The large outliers (up to 14.7 s and 79.8 s)
all occurred in **rep 1** only: first touch of the pinned host memory.
Reps 2–3 are within a few percent.

**Observations so far.**
- In-memory does not fit at either n under the 24 GB budget (needs `4n^2` =
  23.8 GiB at 80k, 95.4 GiB at 160k, against 21.6 GiB usable).
- S2 is PCIe-bound: ~540 ms (80k) and ~2.1 s (160k) per iteration, flat in d,
  i.e. ~4x per doubling of n as `2n^2` predicts.
- S3 v2 beats S2 at every d up to 512, by 3x to 170x. No crossover inside the
  grid, consistent with the predicted `d ~ 737` (cost model, 4090 constants
  would shift it).
- v2 sustains 33–40 TFLOP/s for d >= 16, same as at n=40k; at d=4 only 16
  TFLOP/s. *Correction (gpu8 session):* the cause is padding, not the S
  write. v2 stages d in slabs of BK = 8, so at d=4 half of every FMA is on
  zero padding: 16 TFLOP/s useful is ~32 TFLOP/s executed. S is written once
  per (row, cluster), which is negligible. A BK=4 path would fix it; no real
  dataset has d this small (Letter 16, Acoustic 50).
- v2 is 1.6–2.7x faster than v1 everywhere except the anomaly below.
- *Added by the gpu8 session.* Predicted S2/S3 crossover on this card from
  the measured constants, `d* = F_eff / B_pcie` ≈ 39e12 / 23.7e9 ≈ 1,650
  (B_pcie from S2: 2n^2 = 12.8 GB in ~540 ms at n=80k). Derived, not
  measured: d = 1024 and 2048 runs would confirm it.
- *Added by the gpu8 session.* Likely clock throttling under sustained v2
  load: v2 iterations start fast and settle 10–17% slower (n=80k d=50:
  17, 17 → 19 ms; n=160k d=50: 66 → 77–79 ms; n=160k d=16: 20 → 22–23 ms),
  while v1 (less efficient, less power) is flat (n=160k d=512: 1074–1089 ms).
  Work per iteration barely changes between iterations. The medians over
  iterations 2..30 are therefore the throttled steady state. Record clocks
  and power (`nvidia-smi dmon -s pc`) in future campaigns, also on the A6000.
  *gpu3 session, checked on rep 2 of this campaign* (median of iterations
  10..30 / mean of iterations 2..3): v2 1.00–1.10, **v1 also 1.00–1.08**
  (n=80k d=16: 1.08, d=4: 1.06, d=50: 1.05), S2 1.00. So the drift is not
  v2-specific; it shows at every d <= 128 for both S3 variants, absent at
  d=512. The power-cap reason 0x4 appeared in 21% of samples during a v2
  run (probes section), so throttling is plausible but unproven as the
  cause. Either way the medians over 2..30 are steady-state numbers.
- S2 setup time varied by up to 3x in rep 1 only (first touch of pinned
  host memory, see above); it does not affect S time.
- *gpu3 session:* the 80k/160k S2 vs v2 gap leaves no crossover up to d=512;
  the crossover was measured separately (between d=512 and 1024, see the
  probes section above), so `d* ~ 1,650` does not hold.

**Open anomaly: n=160k, d=512, v2.** 1347 ms, slower than v1 (1083 ms) and at
half the TFLOP/s of every other d >= 16 run. Every one of its 30 iterations is
slow (1297–1427 ms, jittery), while v1 on the same data is flat at ~1080 ms
and v2 at d=128 is flat at 165–167 ms. The run started on an idle card.
**Reproduced in rep 2** (1357.6 ms, iterations 1289–1426, idle start; v1
rep 2 1083.0 ms). Expected from n^2 scaling of the n=80k run (166.2–166.7 ms
over 3 reps, flat): ~666 ms, so v2 is ~2x slower than its own scaling here.
Hypotheses, to test after the sweep: (a) power/clock throttling, since this
is the only v2 run with ~40 s of sustained full load — check with
`nvidia-smi dmon` sampling clocks and power during a rerun; (b) L2 thrashing,
X is 328 MB at this size — check with `ncu`. Do not quote this number until
resolved.
*Added by the gpu8 session:* (c) the auto split differs: P=1 at n=160k but
P=2 at n=80k (the healthy run). At d=512 each resident block's row tile is
128 x 512 x 4 B = 256 KB, and 256 resident blocks hold ~64 MB, nearly the
whole 72 MB L2, so the streamed column tiles stop hitting in L2. One cheap
test separates (a) from (b)/(c): rerun n=160k d=512 v2 with `--s3-split 2`
and `4` while sampling `nvidia-smi dmon -s pc`. If splitting fixes it, the
cause is cache pressure: keep the row tile in shared memory or make the auto
split d-aware. If not, it is power.
*gpu3 session, tested:* rep 3 reproduces it again (median over 3 reps
1357.6 ms). Split 2 and 4 do **not** fix it (1408.8 / 1349.3 ms), and it is
not power or clocks: v2 ran at a higher SM clock (median 2775 MHz) and lower
power (352 W) than v1 (2220 MHz, 381 W) during a sampled rerun. So (a) and
(c) are ruled out; it is part of a broader high-d slowdown, see the probes
section above. Root cause still open, needs `ncu` counters, which gpu3
does not allow.

---

## 2026-12-05 — S3 development on gpu8 (v0, v1, v2) — *dev*

All of this section ran on **gpu8.cplab.cs.nycu.edu.tw** (4x RTX 4090, 24 GB,
CUDA 12.4, build `make ARCH="86 89"`). Timings come from `kkm`'s printed
"S median" (10 iterations, n=40,000, k=10, `--budget-gb 20` unless stated);
raw reports were not kept. Runner: `/home_nfs/yclai/tmp/bench.sh` (outside
the repo). Newest first.

### Discarded: contended large-n attempts (do not quote)

- GPU 2, n=80k and 160k, d=50, v2: both runs started at **100%** foreign
  utilization (another user's 6 GB process, intermittent). 38.9 / 153.0 ms.
- GPU 1, 9 runs, n in {40k, 80k, 160k} x 3 reps, d=50, v2: the card was at
  **100%** (another user's 13 GB job) and the runner of the time only logged
  utilization, it did not wait. n=40k came out 17.6 ms vs 4.39 ms idle (4x
  slower). The runner now waits for < 10% over 3 consecutive 1 s samples and
  aborts after 10 minutes. Superseded by the gpu3 large-n campaign above.

### S3 v2 performance

GPU 2. Build: working tree `52672a40cd5a`, the same one the large-n campaign
used. Runs start after a 2 s settle; † = the GPU showed foreign load right before
the run (unconfirmed, though each matches an idle run). An earlier batch
without the settle read up to 85–100% "before" a run; that was most likely
the tail of the previous run of our own (nvidia-smi averages over its sample
window), and is why the settle was added.

S time vs d (ms):

| d | in-memory | v1 (sorted) | v2 (auto P) | v2 TFLOP/s |
|---|---|---|---|---|
| 4 | 6.870 | 2.175 | 0.829† (26%) / 0.830 | — (padding, see above) |
| 16 | 6.882 | 2.183 | 1.367 | 37.5 |
| 26 | — | 4.134 | 2.536 | 32.8 |
| 50 | 7.056 | 8.813 | 4.389 | 36.5 |
| 128 | 6.800 | 17.057 | 10.230† (94%) / 10.990 | 38 |
| 512 | 7.062 | 72.810 | 42.183 | 38.9 |

- v2 is 1.6–2.6x faster than v1. On the 4090, S3 v2 beats in-memory up to
  at least d=50; the crossover lies between d=50 and d=128.
- Auto split chose P=4 at n=40k (313 row blocks, 256 resident slots).

Split factor, n=40k, d=50: P=1 5.413, P=2 4.440, P=3 4.670, P=4 4.400,
P=6 4.379, P=8 4.415 ms. Splitting gains ~1.2x; P >= 2 all within noise.

Small n, n=10,000, d=50: v2 P=1 0.530 ms, v2 auto (P=3) 0.332 ms,
in-memory 0.511 ms.

Effect of k (n=40k, d=50), S time ms:

| k | v0 (atomic, proposal's design) | v1 | v2 |
|---|---|---|---|
| 10 | 13.925 | 8.361 | 4.384 |
| 100 | 16.130 | 8.645 | 5.225 |
| 1000 | 227.826 | 14.354 | 14.254 (P=3) |

v0 falls back to global atomics at k > 192 and collapses. v2 at k=1000 is
limited by per-cluster tile padding (n/k = 40 points per cluster in
128-column tiles, ~3x the tiles of k=10); +19% at k=100.

### S3 v2 correctness

GPU 2, under ~98% foreign load, which does not affect correctness.


- `bin/test_kkm`: **5112 checks, 0 failed**. Strategies inmem, s1, s2, s3a
  (v0), s3s (v1), s3 (v2), s3p3 (v2 forced to P=3, so some pieces get no
  tiles). Cases include d % 4 == 0 (float4 loads) and != 0, n % 128 = 4,
  d = 1 / 3072, k = 1 / 400 / 1024, empty clusters, one cluster, skewed
  sizes. 30-iteration runs: label agreement 1.00000 for every strategy.
  Bitwise-identical S across repeats for v1, v2, v2 with P=4.
- compute-sanitizer memcheck, racecheck, synccheck, initcheck on v2 with
  (d, k, P) in {(20,10,auto), (21,300,auto), (20,10,3), (13,7,4)}, n=2100:
  0 errors each.

### S3 v0 / v1 first timings

GPU 2, idle before and after the batch; per-run load not logged. Build:
commit `ce761f8` (same tree as `70064f5`).

| d | in-memory | S2 | S3 v0 (atomic) | S3 v1 (sorted) |
|---|---|---|---|---|
| 4 | 6.866 | 146.300 | 6.874 | 2.107 |
| 16 | 6.866 | 146.313 | 7.562 | 2.129 |
| 50 | 6.963 | 146.395 | 13.524 | 8.554 |
| 128 | 6.874 | 146.296 | 21.946 | 17.432 |
| 512 | 7.006 | 146.263 | 79.641 | 72.639 |

- In-memory reads 4n^2 = 6.4 GB in ~6.87 ms: ~930 GB/s, near the 4090's
  1008 GB/s. S2 moves 2n^2 = 3.2 GB in ~146 ms: ~21.9 GB/s over PCIe.
- Sorting columns by cluster is worth ~3.3x at low d, where accumulation,
  not arithmetic, dominated v0: the proposal's "depends on the measured cost
  of kernel evaluation and accumulation" in numbers.

### S3 v0 / v1 correctness

GPU 2, idle.

- `bin/test_kkm`: 5047 checks, 0 failed (inmem, s1, s2, s3a, s3).
- compute-sanitizer (4 tools) on v0 and v1 at k = 10 and 300: 0 errors.
- `kkm --strategy s3 --s3-variant 1 --synthetic 40000 50 --k 10 --check`
  (30 iterations): label agreement 1.000000 with the CPU reference,
  objective rel diff 1.04e-8.

---

## Pending

- S3 high-d slowdown: `ncu` on the 4070 Ti (top section) shows L2 hit rate
  98% -> 50% and long-scoreboard stalls from d=1024, latency-bound, not
  DRAM-bound. Next: confirm the resident-row-tile working-set model on the
  A6000 (predicted cliff near d ≈ 70, 6 MB L2), then fix by tiling d or
  scheduling blocks to share row tiles.
- Confirm the S2/S3 crossover on the 4090 more finely (d = 640, 768, 896 at
  n=80k); bracketed between 512 and 1024 so far.
- Optional: BK=4 path for d <= 4; pack small clusters into shared tiles for
  k >> 100.
- `ncu` roofline for S3 v2 (counters done on the 4070 Ti; the roofline
  section was not collected).
- All A6000 measurements on gpu7 (the report's numbers).
