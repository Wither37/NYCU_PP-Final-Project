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

**Commit hashes before 2026-12-06's squash.** The branch history up to
`a3d8b1b` was squashed into three commits on 2026-12-06. Every commit cited
below as a build (`70064f5`, `3e660e2`, `2626dc4`, `e45ea0a`, `a3d8b1b`)
stays reachable through the tag **`archive/s3-dev-20261206`** (`git log
archive/s3-dev-20261206`). Hashes of the form `git diff | sha1sum` are
working-tree fingerprints, not commits.

**Units:** S time = time to compute `S` (n x k) in one iteration, median, ms.
TFLOP/s for S3 counts `2 n^2 d` flops per iteration (full square, no symmetry
credit).

---

## 2026-12-25 — A6000 (gpu7): Popcorn at d = 26, 10 repetitions — *final*

Why: Fig. 4(b) had a bump at d = 26 (15.59 ms). Its 3 repetitions in `vs_d`
were 15.59, 10.38 and 16.55 ms: two hit Popcorn's slow mode, so the median did.

- Host `gpu7.cplab.cs.nycu.edu.tw`, GPU 4 only, 01:35:28–01:36:19 (+08).
  GPU 4 at 0 %, 18 MiB before (541 MiB with our own placeholder), no run
  contended; host load 19. GPUs 0–3 and 6–8 busy with other users' jobs.
- Build: Popcorn `78dc203`, `popcorn_bench` sha1 `0979f451…`, run from the
  frozen copy of `40897e7` in `/home_nfs/yclai/kkm_20261222`.
- `experiments/popcorn10_vs_d26.json`: n = 40k, k = 10, 48 GB, 30 iterations.

`iter_ms_mean`, 10 runs: **median 10.07 ms**, min 10.03, max 11.48 (rep 0);
none in the slow mode, none discarded. The figure uses this median, as it does
the other `popcorn10_*` sweeps. Archive: `experiments/archive/popcorn10_vs_d26/`.

---

## 2026-12-23 — A6000 (gpu7): S1 row/column kernel time per iteration vs in-memory (nsys)

- Host `gpu7.cplab.cs.nycu.edu.tw`, GPU 0 only, four runs one after another,
  16:25–16:26 (+08). GPU 0 at 0 %, 18 MiB before and after every run. Host
  load was very high (340–355, other users' CPU jobs); it does not enter the
  GPU kernel durations, but do not use these runs' `total_ms`/`setup_ms`.
- Build: the frozen copy of `40897e7` in `/home_nfs/yclai/kkm_20261222` (no
  source changes, CUDA 12.4, sm_86), `bin/kkm` sha1 `572827e6…`.
- nsys 2025.6.3, `-t cuda`; `kkm --strategy {s1,inmem} --synthetic 40000 50
  --k {10,50} --budget-gb 48`, 30 iterations, seed 1, tile 4096. One run each.
- Kernel time summed per iteration; median (min–max) over iterations 2..30, ms:

| k | S1 `accum_rows` (55 calls) | S1 `accum_cols` (45 calls) | S1 rows + cols | in-memory `accum_rows` (1 call) |
|---|---|---|---|---|
| 10 | 9.616 (9.590–10.322) | 5.941 (5.845–6.115) | 15.557 | 13.496 (13.046–15.099) |
| 50 | 7.479 (7.329–7.513) | 6.473 (6.346–6.574) | 13.952 | 9.108 (9.083–9.124) |

"rows + cols" is the sum of the two medians. It agrees with `s_ms_med` of the
unprofiled sweeps: S1 15.54–15.60 (`vs_d`) and 13.89–14.04 (`vs_d_k50`),
in-memory 13.39 and 9.12. No runs discarded.

Raw (`.nsys-rep`, trace CSVs): `/home_nfs/yclai/kkm_20261222/results/nsys_s1_breakdown/`;
summaries and scripts: `experiments/archive/nsys_s1_breakdown/`
(`per_iteration.py DIR` needs the trace CSVs).

---

## 2026-12-22 — 4070 Ti (PC): S1 vs in-memory DRAM bytes per iteration (ncu) — *final candidate*

Question: does S1 read its 2n² triangle once or twice per iteration? It runs
two kernels per off-diagonal tile (`accum_rows`, then `accum_cols`,
`src/s1_symtiles.cu` compute_S), so each tile goes through L2 twice.

- Host `DESKTOP-RTGAENL.localdomain` (WSL2), RTX 4070 Ti (sm_89, 48 MB L2),
  the only GPU. Foreign load before: 5 % util, 1.9 GB used (desktop); after: 2 %.
- Build 40897e7, `git diff HEAD | sha1sum` = c0c3096b… (no diff under `src/`),
  `make -B NVCC=.cuda/bin/nvcc ARCH="86 89"`.
- `ncu 2026.1 --cache-control none --clock-control base -k regex:accum
  --metrics dram__bytes_read.sum,lts__t_sector_hit_rate.pct,gpu__time_duration.sum`
  on `kkm --strategy {s1,inmem} --synthetic 40000 50 --k 10 --iters 2 --budget-gb 10`.
  `--cache-control none` keeps any L2 reuse between the row and column kernels.

| per iteration (iter 2) | DRAM read | / 4n² (6.4 GB) |
|---|---|---|
| S1 `accum_rows` (55 tiles) | 3.552 GB | |
| S1 `accum_cols` (45 off-diagonal tiles) | 2.909 GB | |
| **S1 total** | **6.461 GB** | **1.010** |
| in-memory `accum_rows` | 6.446 GB | 1.007 |

Iteration 1 agrees (S1 6.450 GB, in-memory 6.433 GB). Model, tile 4096: stored
3.52 GB (2n² + half the diagonal tiles), read 6.40 GB = exactly 4n²; the
column pass reads 2.88 GB modelled vs 2.91 GB measured, so the second read gets
practically nothing from L2 even with 48 MB (one tile is 64 MiB; L2 hit rate
of the column kernel ≈ 8 %). On the A6000's 6 MB L2 it can only be worse.
**S1's byte basis is 4n², not 2n².** Fixed on 2026-12-25 in
`scripts/roofline.py` (which now also counts S2's copied tiles exactly) and
`scripts/export_slide_csv.py`; the report's Table 3 already used 4n². Profiler kernel times are under `--clock-control
base` and not comparable with the A6000 timings.

---

## 2026-12-22 — A6000 (gpu7): FlashKKM at large d fixed, k = 50 d sweep, S3 split factor, S3 iteration breakdown, CPU k = 50/100 — *final candidate*

For the presentation. Raw reports: `/home_nfs/yclai/kkm_20261222/results/`
(`flash2_datasets`, `flash2_vs_d`, `vs_d_k50`, `popcorn10_vs_d_k50`,
`s3_split_a6000`, `datasets_cpu_k50`, `nsys_s3_breakdown`, the `.nsys-rep`
there too). Summaries: `experiments/archive/<same names>/`, batch scripts and
logs in `experiments/archive/campaign_20261222/`. Slide CSVs:
`scripts/export_slide_csv.py` -> `presentation/data/`.

**Setup.** Host `gpu7.cplab.cs.nycu.edu.tw`. Frozen copy of commit `40897e7`
(`git archive`, no working-tree changes) plus the six new specs, in
`/home_nfs/yclai/kkm_20261222` (data/ and .popcorn/ symlinked to the NFS
clone); reports carry `KKM_GIT = "40897e7 (frozen copy ...)"`. kkm CUDA 12.4,
sm_86; Popcorn `78dc203`, CUDA 12.9, `LD_LIBRARY_PATH` unset. 30 iterations,
seed 1. `test_kkm` first: 5214 checks, 0 failed. **The lab administrator
allowed up to four GPUs at once for this campaign** (the user asked them on
2026-12-22); each job ran on its own card:

| job | GPU | time (+08) | foreign load before |
|---|---|---|---|
| flash2_datasets, flash2_vs_d, vs_d_k50 (then popcorn10_vs_d_k50: all skipped, already done) | 2 | 03:43–04:31 | 0%, 18 MiB; GPUs 0, 1, 6 of others busy |
| popcorn10_vs_d_k50 | 3 | 04:00–04:17 | 0%, 18 MiB |
| s3_split_a6000 | 4 | 04:00–04:17 | 0%, 18 MiB |
| nsys S3 breakdown (6 runs) | 5 | 04:00–04:02 | 0%, 18 MiB |
| datasets_cpu_k50 (CPU only, after all GPU jobs) | — | 04:31–04:45 | host load 20.4 (1-min) at start |

**0 of 752 sweep runs contended, 0 errors.** Host load (foreign) was 15–28
except a spike to 72–85 between 04:09 and 04:17 (+08); the runs started in it
deviate from the other reps of their config by -1.0..+0.9% (vs_d_k50) and
-0.8..+2.6% (split): kept. One Popcorn rep in the spike is +81%, its known slow
mode; the 10-rep median absorbs it. No runs discarded.

### FlashKKM at large d: cause and fix

Popcorn's `launch_precision` (`src/flash/flash_kernel.cu`) switches to a
3-stage cp.async pipeline from 12 k-tiles (d_pad >= 384 TF32, >= 768 FP16),
a threshold tuned on an A100. That variant needs ~105.5 KB of shared memory
per block (3 x 32 KB point stages, 8.5 KB one-hot tiles, 1 KB norms); sm_86
allows 99 KB. `cudaFuncSetAttribute` fails unchecked and the launch returns
`invalid argument` — the "d limit" recorded on 2026-12-07 (TF32 fails at
512, FP16 at 737) and on the 4070 Ti. Popcorn's own override
`POPCORN_FLASH_STAGES=2` (~78 KB, any d) fixes it. Stages only set the
prefetch depth of the k-tile ring buffer: the MMA sequence, precision and
accumulation order are unchanged, so it is still FlashKKM; only its tuning
differs from what the authors would pick on an A100. Set for the whole batch
on GPU 2; below the thresholds it is Popcorn's default anyway (FP16 d=256 /
512: 25.03 / 36.10 ms vs 25.04 / 36.18 on 2026-12-07).

FlashKKM, `iter_ms_mean`, median of 3 (ms):

| | k | TF32 | FP16 | S3 | in-mem | Popcorn |
|---|---|---|---|---|---|---|
| MNIST 60k x 780 | 10 | 128.2 | 96.7 | 502 | 37.2 | 23.0 |
| | 50 / 100 | 129.0 / 129.5 | 96.4 / 96.8 | 500 / 515 | 21.2 / 21.2 | 23.0 / 23.4 |
| CIFAR-10 50k x 3072 | 10 | 224.0 | 128.6 | 1917 | 20.2 | 16.4 |
| | 50 / 100 | 227.1 / 227.6 | 129.2 / 129.5 | 1952 / 2023 | 15.3 / 16.0 | 16.2 / 16.7 |

d sweep, n=40k, k=10 (`flash2_vs_d`): TF32 45.2 / 54.7 / 60.9 / 94.9 / 146.2
ms and FP16 36.1 / 41.1 / 45.3 / 61.7 / 82.9 ms at d = 512 / 737 / 1024 /
2048 / 3072. Above d ≈ 100 FlashKKM is the fastest method that does not store
K (S3 / FP16 = 2.9 at d=512, 14.6 at 3072), but it stays 2.6–14x slower than
in-memory and Popcorn there. Peak memory 0.37–1.17 GiB. Objective vs our
in-memory: within 2.4e-4 on the d sweep, 6.9e-4 on MNIST, 2.1e-3 on
CIFAR-10 k=100 (TF32/FP16 rounding flips labels; FP32 strategies agree to
~1e-5).

### k = 50 d sweep (n=40k, `vs_d_k50`, Popcorn `popcorn10_vs_d_k50`)

All 7 methods at the 17 d of `vs_d`. In-memory is flat at 9.28–9.34 ms (10.6
at d=2), S1 13.9–14.5, S2 136.7–137.5, Popcorn 10.1–10.5. S3 2.07 ms at d=2,
10.89 at 50, 101.6 at 512, 1239 at 3072. Crossovers at k=50: S3 vs
in-memory between d=40 (7.91 vs 9.29) and 44 (9.33 vs 9.28), as `xover_k50`
(≈ 43); S3 vs S2 between 512 and 737; FlashKKM FP16 vs S3 between 64 and
100; TF32 vs S3 between 128 and 256. Overlap with earlier sweeps (d=50):
in-memory 9.30 vs 9.29 (vs_k), S3 10.89 vs 10.86.

### S3 split factor P on the A6000 (`s3_split_a6000`, S ms, 5 reps)

| n (row blocks) | d | P=1 | auto (P) | best fixed P | auto / P=1 |
|---|---|---|---|---|---|
| 10k (79) | 16 | 0.279 | 0.228 (2) | 0.228 (2) | 1.23x faster |
| 10k (79) | 50 | 0.730 | 0.628 (2) | 0.629 (2) | 1.16x |
| 40k (313) | 16 | 3.122 | 3.122 (1) | 3.023 (4) | 1.00x |
| 40k (313) | 50 | 10.116 | 10.075 (2) | 9.753 (4, 8) | 1.00x |
| 100k (782) | 16 | 19.372 | 18.557 (3) | 18.557 (3) | 1.04x |
| 100k (782) | 50 | 63.715 | 60.617 (3) | 60.617 (3) | 1.05x |

With 168 resident slots, splitting matters when the row blocks do not fill
the GPU (n=10k: 16–23%); at n >= 40k it is worth <= 5%. At n=40k P=4 beats
the auto choice by 3.2% (d=50): the heuristic is not optimal there. The
4090 numbers (P=1 5.41 vs 4.4 ms, 1.2x at n=40k) do not carry over.

### S3 iteration breakdown (Nsight Systems 2025.6, `nsys_s3_breakdown`)

Kernel time per iteration (30 iterations) as share of the iteration under
nsys. Sort = `chunk_count` + `plan` + `scatter` + `gather`; S = the s3 kernel
+ `reduce_parts`; assignment = `cluster_stats` + `argmin` + `finalize`; rest =
launch gaps and host sync.

| config | iter ms | sort | S | assignment | rest |
|---|---|---|---|---|---|
| n=40k d=50 k=10 | 10.07 | 0.50% | 97.5% | 1.2% | 0.8% |
| n=40k d=50 k=100 | 12.11 | 0.53% | 95.8% | 2.6% | 1.0% |
| n=40k d=1024 k=10 | 321.2 | 0.16% | 99.8% | 0.04% | 0.05% |
| n=10k d=50 k=10 | 0.73 | 3.2% | 81.9% | 4.6% | 10.3% |
| Acoustic k=10 | 37.86 | 0.22% | 98.4% | 0.64% | 0.70% |
| Letter k=10 | 0.33 | 6.2% | 64.4% | 11.1% | 18.4% |

### CPU (64 threads) on the datasets at k = 50 / 100 (`datasets_cpu_k50`)

`iter_ms_mean`: Letter 2.61 / 2.54, Acoustic 170.1 / 170.3, MNIST 96.5 /
110.8, CIFAR-10 61.7 / 63.4 ms (k=10, 2026-12-07: 3.82 / 206.8 / 123.9 /
95.3). Setup (CPU builds K) 0.22–67 s. Host load caveat as on 2026-12-07:
`host_load_before` (20.7–64) includes our own previous 64-thread run; foreign
load was ~15–28 before the batch.

---

## 2026-12-08 — A6000 (gpu7): Popcorn 10 reps, S3 v0–v3 on one GPU, skewed labels, OpenMP NUMA; cost-model Popcorn term, selector held-out split — *final candidate* (OpenMP: *with caveat*)

Requested by the 2026-12-07/08 report reviews (runs 1–5, items A–C).
Raw reports: `results/{popcorn10_vs_d,popcorn10_vs_n,popcorn10_datasets,a6000_v0,skew_frozen,skew_free,cpu_threads_default,cpu_threads_close,cpu_threads_interleave,nsys_a6000}/`;
batch scripts, logs, ad-hoc analysis scripts and the calibrated profile:
`results/campaign_20261208/` (`analyze_popcorn.py`, `analyze_skew.py`,
`analyze_cpu.py`, `cal4.json`).

**Setup.** Host `gpu7.cplab.cs.nycu.edu.tw`. Two builds, both from
`b005b31`, frozen as local copies for the whole campaign so other sessions
rebuilding `bin/` could not change them mid-run:

- runs 2–4 (Popcorn, v0, OpenMP): `b005b31` + working tree, `git diff HEAD |
  sha1sum` = `24c35f12` (no source change vs HEAD; `scripts/sweep.py` now
  also records SM/memory clock, pstate, temperature and power before/after
  each run). Reports: `KKM_GIT = "b005b31-dirty (diff 24c35f12)"`.
- run 1 (skew): the code added today, below (`src/` + `tests/` diff
  fingerprint `27c5388f`; whole tree at build time `f8338b6d`). The
  working tree after porting everything back is `48904e61`.

Popcorn `78dc203`, CUDA 12.9, run with `LD_LIBRARY_PATH` unset. kkm CUDA
12.4, sm_86, 30 iterations, seed 1. One GPU at a time via
`scripts/run_sweeps.sh` (placeholder held); sweeps interleave reps.

| step | time (+08) | GPU | foreign load before |
|---|---|---|---|
| runs 2+3: popcorn10_vs_d, _vs_n, _datasets, _datasets_s3, a6000_v0, a6000_v0_k1000 | 02:10–03:32 | 5 | 0%, 18 MiB; **0 of 840 runs contended** |
| run 4: OpenMP (cpu_threads_{default,close,interleave}) | 05:02–05:16 | none (CPU only) | host load 41–51 on 128 threads (see caveat) |
| run 1: `test_kkm` (5214 checks, 0 failed), then skew_frozen, skew_frozen_s3v0, skew_free | 05:17–05:44 | 2 | 0%, 18 MiB; 0 of 252 runs contended |

No runs discarded. **NFS incident:** from ~01:30 to ~05:00 writes to this
NFS tree intermittently failed with ENOSPC (even 100 KB files; one 20 MB
test truncated at 18.6 MB) while `df` showed 1.98 TB free. Cause unknown
(not shown to be a quota). All work was done on local disk
(`/home/yclai/kkm_20261208`, `/home/yclai/kkm_dev`) and copied back at
05:45, when a 20 MB test write succeeded; copies verified with `cmp` /
`diff -rq`.

### New code (run 1)

- `kkm --init-skew S` (0..10): initial labels drawn from Zipf(S) over the k
  clusters (`initial_labels(n, k, seed, skew)` in `src/data.cpp`; S = 0 is
  bit-identical to the old `splitmix64 % k`).
- `--record-sizes 1`: report gets `cluster_sizes` (sizes entering each
  iteration) and `final_sizes` (GPU: k ints copied per iteration).
- `--freeze-labels 1` (GPU only): keep the initial labels every iteration,
  so S time is measured at a fixed size distribution. Needed because a
  skewed start **dissolves after one iteration** (s = 1.5, k = 10: largest
  cluster 50.7% → 20.0% at iteration 2; see free-running table).
- Tests: `test_init_skew` (CPU: S = 0 equals the old formula, determinism,
  range, counts within 5 sd of Zipf) and `test_gpu_record_sizes` (inmem, s3
  sizes equal the CPU's over 5 iterations at s = 1.5; frozen labels keep
  the sizes). `make test-cpu` 4957 checks, GPU `test_kkm` 5214, 0 failed.
- Specs: `experiments/skew_frozen.json`, `skew_frozen_s3v0.json`,
  `skew_free.json`. `scripts/sweep.py` FLAGS: `init_skew`, `record_sizes`,
  `freeze_labels`.

### Run 1 — skewed cluster sizes (n = 40k, d = 50, 48 GB, 3 reps)

Frozen labels, S time median (ms), and ratio to the uniform start (s = 0).
"largest" = share of the largest cluster; at k = 100, s = 2 / 3, 98 / 40
clusters are non-empty.

| strategy | k | s=0 | s=1 | s=1.25 | s=1.5 | s=2 | s=3 |
|---|---|---|---|---|---|---|---|
| largest share | 10 | 10.3% | 34.5% | 42.5% | 50.7% | 64.9% | 83.7% |
| in-memory | 10 | 10.28 | 16.44 (1.60) | 19.62 (1.91) | 22.90 (2.23) | 28.42 (2.77) | 35.96 (3.50) |
| S1 | 10 | 13.80 | 18.10 (1.31) | 20.54 (1.49) | 22.95 (1.66) | 27.31 (1.98) | 33.14 (2.40) |
| S2 | 10 | 137.01 | 138.30 (1.01) | 138.74 (1.01) | 138.94 (1.01) | 139.54 (1.02) | 140.17 (1.02) |
| S3 (v3) | 10 | 10.14 | 10.10 (1.00) | 10.05 (0.99) | 10.04 (0.99) | 10.04 (0.99) | 10.07 (0.99) |
| S3 v0 (atomic) | 10 | 26.89 | 28.75 (1.07) | 30.19 (1.12) | 31.38 (1.17) | 33.93 (1.26) | 37.45 (1.39) |
| largest share | 100 | 1.1% | 19.5% | 30.2% | 41.8% | 61.6% | 83.4% |
| in-memory | 100 | 9.12 | 11.24 (1.23) | 14.92 (1.64) | 19.43 (2.13) | 27.31 (3.00) | 35.96 (3.94) |
| S1 | 100 | 14.87 | 15.96 (1.07) | 18.46 (1.24) | 21.61 (1.45) | 27.22 (1.83) | 33.57 (2.26) |
| S2 | 100 | 136.77 | 137.63 (1.01) | 138.25 (1.01) | 138.94 (1.02) | 139.63 (1.02) | 140.16 (1.02) |
| S3 (v3) | 100 | 12.00 | 11.66 (0.97) | 11.67 (0.97) | 12.00 (1.00) | 12.53 (1.04) | 11.05 (0.92) |
| S3 v0 (atomic) | 100 | 31.83 | 33.79 (1.06) | 35.94 (1.13) | 38.95 (1.22) | 44.69 (1.40) | 51.66 (1.62) |

Rep spread ≤ 1.4%. **Reading:** S3's sorted-column design is insensitive to
skew (±8%); S2 is PCIe-bound (+2%). In-memory and S1 slow down up to
3.5–3.9x / 2.3–2.4x as one cluster dominates, and v0's atomics 1.4–1.6x:
the kernels that accumulate into S by label contend on the big cluster's
column. (Mechanism inferred from which kernels slow down, not profiled.)
At s = 1–1.5, the range the review asked for: in-memory 1.2–2.2x slower, S3
unchanged.

Free-running (labels updated; same configs, s = 0 / 1 / 1.5): the skew is
gone after iteration 1 for every strategy (k = 10: largest share at
iteration 2 is 20–23% from any start, 7–8 clusters non-empty by iteration
30; k = 100: 4–5%, 71–89 non-empty). All strategies give identical
size trajectories and objectives. Iteration-1 S time shows the skew
(in-memory k = 10: 9.96 / 16.51 / 24.79 ms), the median over iterations 2..30
does not (13.4 / 13.4 / 12.6). Histograms: `cluster_sizes` in each report.

### Run 2 — Popcorn, 10 reps (48 GB, k = 10, iteration ms `iter_ms_mean`)

vs_d at n = 40k: median (min–max).

| d | 32 | 40 | 45 | 50 | 55 | 57 | 60 | 64 | 80 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Popcorn | 10.29 (10.06–10.90) | 10.40 | 10.41 | 10.35 (10.15–11.17) | 10.46 (–15.32) | 10.27 (–16.26) | 10.33 (–14.39) | 10.50 (–14.16) | 10.33 (–15.71) | 10.29 |
| S3 | 6.09 | 7.38 | 8.73 | 10.12 | **10.10** | **11.49** | 11.51 | 11.50 | 14.18 | 18.37 |
| in-memory | 15.37 | 10.72 | 12.96 | 13.68 | 12.89 | 15.45 | 15.19 | 12.95 | 13.65 | 12.16 |

**Measured S3/Popcorn crossover: between d = 55 and 57**, at S3's step at
d = 56 (slab rounding). S3/in-memory spreads ≤ 1%.

vs_n at d = 50: median (min).

| n | 40k | 60k | 76k | 80k | 100k | 107k |
|---|---|---|---|---|---|---|
| Popcorn | 10.50 (10.26) | 22.14 (21.89) | 35.16 (34.76) | 39.16 (38.52) | 59.65 (59.14) | 68.21 (67.83) |
| S3 | 10.18 | 22.90 | 36.04 | 39.15 | 60.97 | 69.75 |
| in-memory | 13.77 | 29.29 | 43.64 | 48.20 | 81.41 | 87.86 |

S3 vs Popcorn: −3.0% (40k), +3.4% (60k), +2.5% (76k), 0.0% (80k), +2.2%
(100k), +2.3% (107k). "Matches Popcorn at n = 100k" should read "within
2.5% at n >= 76k" (or "within 3.5% at every n").

Datasets (k = 10 / 50 / 100, median of 10):

| dataset | Popcorn | in-memory | S3 |
|---|---|---|---|
| Letter | 1.50 / 1.65 / 1.76 | 1.12 / 0.733 / 0.780 | **0.314 / 0.401 / 0.509** |
| Acoustic | 39.27 / 39.04 / 40.01 | 44.52 / **36.86 / 36.82** | **37.65** / 39.06 / 40.52 |
| MNIST | **23.01** / 23.03 / 23.41 | 37.10 / **21.17 / 21.16** | – |
| CIFAR-10 | **16.38** / 16.18 / 16.71 | 20.20 / **15.32 / 16.02** | – |

Same winners as the 3-rep campaign of 2026-12-07.

**Popcorn bimodality.** About 10% of Popcorn runs land in a slow mode
40–60% above the median (vs_d 11/100, vs_n 4/60; Letter k = 100: 3 runs
at ~10 ms). The slow runs are not correlated with rep index, nor with SM
clock, pstate, temperature (all logged now) or host load before the run. It
looks random per process (whole run slow, not single iterations). Our
strategies show no such mode (spread ≤ 1%). Quote Popcorn's **median**.

### Run 3 — S3 v0–v3 on the A6000 (n = 40k, 24 GB, 3 reps, S ms, TFLOP/s)

| d, k | v0 atomic | v1 sorted | v2 + 128x128 core | v3 + L2 order |
|---|---|---|---|---|
| 4, 10 | 11.82 (1.1) | 5.02 (2.6) | 1.79 (7.1) | 1.80 (7.1) |
| 16, 10 | 12.88 (4.0) | 5.14 (10.0) | 3.12 (16.4) | 3.11 (16.5) |
| 50, 10 | 28.12 (5.7) | 19.78 (8.1) | 10.82 (14.8) | 10.08 (15.9) |
| 256, 10 | 96.34 (8.5) | 86.86 (9.4) | 50.38 (16.3) | 45.77 (17.9) |
| 50, 1000 | 278.6 (0.57) | 33.63 (4.8) | 29.61 (5.4) | 29.04 (5.5) |

Rep spread ≤ 2.4%. Replaces the mixed-GPU v0 row of the report's Table 4.

### Run 4 — OpenMP scaling (n = 20k, d = 50, k = 10, iteration ms, 3 reps)

**Caveat: host load 41–51 (other users) on 128 hardware threads throughout**;
the batch waited 90 min for load < 32 and then ran anyway. Single-thread
time is 290–350 ms vs 243.5 ms at load 5–9 on 2026-12-06. GB/s = `4n^2`
bytes of K per iteration / iteration time.

| threads | default ms (GB/s) | close, cores ms (GB/s) | interleave ms (GB/s) |
|---|---|---|---|
| 1 | 289.6 (5.5) | 350.2 (4.6) | 318.6 (5.0) |
| 2 | 203.5 (7.9) | 175.9 (9.1) | 167.6 (9.5) |
| 4 | 109.0 (14.7) | 98.8 (16.2) | 108.6 (14.7) |
| 8 | 55.0 (29.1) | 54.3 (29.5) | 54.2 (29.5) |
| 16 | 27.9 (57.5) | 34.8 (46.0) | 27.9 (57.4) |
| 24 | 18.7 (85.5) | 19.4 (82.5) | 19.5 (82.3) |
| 32 | 15.3 (104.5) | 19.4 (82.6) | 15.0 (106.4) |
| 48 | 16.6 (96.5) | 12.5 (128.2) | 16.5 (96.7) |
| 64 | 13.7 (116.8) | **10.3 (156.0)** | 12.9 (124.0) |

Close = `OMP_PROC_BIND=close OMP_PLACES=cores`; interleave = `numactl
--interleave=all` (`scripts/kkm_interleave.sh`). Rep spread up to 65%
at some points (default 48 threads), mostly < 10%.
**Reading:** between 4 and 32 threads no variant is consistently ahead
(single points differ by up to 25% in either direction, as expected on a
loaded host). Interleaving K's
pages gives ≤ 6% at 64 threads, so first-touch placement of K on one node
is **not** the main limit. Pinning threads (close) is 25% faster at 64
threads and the only variant whose 48/64-thread points keep scaling. This
suggests thread migration under foreign load, not NUMA placement, is what
flattens scaling past 32 threads (inferred, not measured). No rerun planned
(decided 2026-12-08): gpu7 is shared and will not be quiet, and the CPU numbers
must come from the same server as the GPU ones. The report quotes these runs
as a pinning/interleave comparison at load 41-51; its speedups are from
2026-12-06 (load 5-9).

### Run 5 — S2 nsys timeline

`results/nsys_a6000/` is the A6000 trace of 2026-12-07 (copied from
`/home/twchou/NYCU_PP-Final-Project/results/nsys/`, unchanged).
`scripts/s2_timeline.py` reproduces 99.5% of kernel time hidden and a 25.55
GB/s link. Figure `plots/s2_timeline_a6000.{pdf,png}`. The legend now sits
below the axis.

### A — cost model: Popcorn term (`scripts/costmodel.py`)

`T_popcorn = 4n^2 / B_popcorn` (n x n fp32 K read once per iteration, as
in-memory). Popcorn's memory is `4n^2` for the GEMM path, `2 x 4n^2` when
n/d <= 100 (SYRK path, second n x n buffer, `GEMM_THRESHOLD` in Popcorn's
`common.h`), plus a 32 MiB allowance. This predicts feasibility correctly
for every Popcorn run: vs_n 120/120, datasets 60/60, datasets_24g 12/12,
vs_d 85/85.

- Calibrated like in-memory on vs_d: the 3-rep `vs_d_popcorn` (n = 40k)
  gives B_popcorn = 611.5 GB/s, the 10-rep `popcorn10_vs_d` 618.9 GB/s
  (median over d, `iter_ms_mean`). Profile:
  `experiments/a6000_measured_popcorn.json` (= `a6000_measured` with
  B_popcorn 618.9). Recalibrating on `results/vs_d` reproduces B_gpu 481.33
  and B_pcie 25.51 exactly.
- Crossovers (leading terms): S3 vs in-memory **73.7**, vs S2 **576.8**, vs
  Popcorn **51.4** with the vs_d F_eff table. With the F_eff table from
  `popcorn10_vs_d` alone it is 55.5, because that table has d = 55, just
  below S3's step at 56. Measured: 55–57. The model's linear interpolation
  of F_eff cannot represent the step; quote "≈ 51–55 modelled, 55–57
  measured".
- Held-out check on vs_n (n ≠ 40k): predicted / measured Popcorn time,
  median 0.96.
- Tests: `scripts/test_costmodel.py` class `PopcornTerm`; 13 tests OK.

### B — selector, held-out vs calibration-set configs

`costmodel.py select` now takes several CSVs, `--exclude COL=VALUE`, and
Popcorn as a candidate (`--no-popcorn` to drop it). The 82 pooled configs
of 2026-12-06 (67/82 = 81.7%, reproduced) include the n = 40k crossover
sweeps, which share n with the calibration sweep. Split:

| set | candidates | metric | accuracy | regret median / mean / max |
|---|---|---|---|---|
| held-out: vs_n, datasets, datasets_24g, large_n, n ≠ 40k | in-mem, S1, S2, S3 | `iter_ms_med` | 37/39 = 94.9% | 0 / 0.5% / 12.2% |
| held-out, same | + Popcorn | `iter_ms_mean` | 26/39 = 66.7% | 0 / 2.5% / 35.7% |
| n = 40k: vs_n, vs_k, xover_* | in-mem, S1, S2, S3 (+ Popcorn) | `iter_ms_med` / `_mean` | 30/43 = 69.8% | 0 / 6.0% / 51.5% (5.8 / 50.3 with Popcorn) |

Popcorn misses: near-ties at d = 50 (1–3% regret), in-memory at k >= 50
(B_gpu depends on k, not in the model), Letter at 24 GB (fixed overheads
dominate). Commands: see `results/campaign_20261208/` and the
`costmodel.py select --help`.

### C — report figure labels

Done 2026-12-08 in the WSL clone (where `report/` lives): the runs.csv of
`popcorn10_*`, `a6000_v0`, `skew_*` and `cpu_threads_*` copied from this
campaign (the last four collected on gpu7 to stdout, nothing written on NFS);
`report/figures/make_data.py` now takes medians for every strategy, Popcorn
from `popcorn10_*` where present, the `a6000_measured_popcorn` profile, and
v0 from `a6000_v0`. Report rebuilt: 8 pages, no overfull boxes.

### Report text affected

- Crossover vs Popcorn: 55–57 measured, ≈ 51–55 modelled (was "≈ 52").
- Large n: S3 "within 2.5% of Popcorn at n >= 76k", not "matches".
- Selector: quote held-out 94.9% (4 strategies) / 66.7% (with Popcorn)
  separately from the n = 40k set (69.8%), not the pooled 81.7%.
- Table 4: v0 row from run 3 (A6000).
- New: skew robustness (run 1). OpenMP: pinning matters more than
  interleaving, with the host-load caveat.

---

## 2026-12-07 — A6000 (gpu7): Popcorn + FlashKKM baseline, datasets with new Letter and CIFAR-10 — *final candidate*

**Setup.** Host `gpu7.cplab.cs.nycu.edu.tw`. Build `e018546` + uncommitted
working tree (`git diff HEAD | sha1sum` = `a5341cbb`: CLAUDE.md, RESULTS.md,
SUMMARY, `baselines/popcorn/build.sh` lib64 fix, `scripts/datasets.sha256`;
untracked `experiments/a6000_measured.json` and, new today,
`experiments/vs_k_popcorn.json`, `experiments/datasets_cpu.json`). Reports
record `KKM_GIT = "e018546-dirty (diff a5341cbb: ...)"`. kkm: CUDA 12.4,
sm_86. Popcorn `78dc203`, system CUDA 12.9 (`/usr/local/cuda-12.9`), g++-13,
sm_86. 30 iterations, seed 1, 3 reps (datasets_24g: 1). One GPU at a time,
`run_sweeps.sh` with placeholder held. Logs: `results/batch_20261207.log`,
`results/phase5.log`, `phase6.log`, `phase7.log` (scripts `results/phase{5,6,7}.sh`).

| step | time (+08) | GPU | foreign load before the batch |
|---|---|---|---|
| Popcorn smoke test | 02:03–02:04 | 9 | 0%, 18 MiB (all others 81–100% except GPU 6, 0%) |
| main batch: datasets, datasets_24g, vs_n_popcorn, vs_d_popcorn | 02:04–03:15 | 9 | 0%, 18 MiB |
| 5a contended/error reruns (only the FlashKKM d-limit errors, which fail again) | 03:16–03:20 | 4 | 0%, 18 MiB |
| 5b vs_k_popcorn | 03:20–03:24 | 8 | 0%, 18 MiB |
| 5c `--check` Letter/CIFAR-10 | 03:24–03:34 | 4 | 0–9% (our placeholder 541 MiB) |
| 5d CPU baseline (**discarded**, host load, see below) | 03:34–03:42 | 4 (placeholder only) | – |
| 6 same-session inmem / S3 on vs_n, vs_d, vs_k | 03:43–04:12 | 5 | 0% |
| 7 CPU baseline rerun (waited for host load < 32) | 12:43–12:51 | 8 (placeholder only) | 0% |

Every sweep run started at **0% foreign GPU utilization** with 541–542 MiB
used (our placeholder); none flagged contended. Host load (1 min) 12–55
during the GPU sweeps.

**Popcorn smoke test: environment trap.** The first smoke test failed
(`cudaErrorIllegalAddress`, the CUDA 12.4 SpMV bug). Cause: the login
profile exports `LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64`, which wins over
`libpopcorn.so`'s RUNPATH, so cuBLAS/cuSPARSE/nvJitLink were loaded from 12.4
(`ldd` shows it). With `env -u LD_LIBRARY_PATH` everything resolves to 12.9
and the smoke test passes: Popcorn objective rel diff vs kkm inmem
**1.52e-7** (tolerance 1e-5), FlashKKM TF32 2.46e-4. **Always run Popcorn
with `LD_LIBRARY_PATH` unset** (the phase scripts do). Popcorn not patched.
Since 18:45 `scripts/sweep.py` drops `LD_LIBRARY_PATH` for the `popcorn*`
strategies and `build.sh`'s smoke test does too; by hand, use `env -u`.
Every ok Popcorn run did all 30 iterations (`n_iter` = 30, 475 runs).

Housekeeping: the overnight dataset results (Letter n=15000) moved to
`results/datasets_20261206_letter15k/`; `results/datasets/` is today's.

**Timing metric.** Popcorn has only `iter_ms_mean` (run time / 30, iteration
1 included); ours are given on the same column. Popcorn's reps are often
bimodal (e.g. 10.3 / 10.4 / 16.1 ms at vs_d d=16) with the GPU idle, so its
rep spread reaches 56% where ours is < 2%; tables give medians, and the
Popcorn min is quoted where it matters.

### Popcorn vs our in-memory (same layout: full K on the GPU)

vs_n, d=50, k=10 (`iter_ms_mean`, ms, median of 3; budgets agree within 2%,
48 GB shown; peak GiB):

| n | inmem | Popcorn | Popcorn / inmem | inmem GiB | Popcorn GiB |
|---|---|---|---|---|---|
| 10k | 0.91 | 1.45 | 1.60 | 0.375 | 0.387 |
| 20k | 3.23 | 3.27 | 1.01 | 1.495 | 1.506 |
| 40k | 13.59 | 13.89 (24 GB: 10.35) | 0.76–1.02 | 5.970 | 5.980 |
| 60k | 28.85 | 22.13 | 0.77 | 13.425 | 13.436 |
| 76k | 42.90 | 34.76 | 0.81 | 21.535 | 21.545 |
| 80k | 47.48 | 39.19 | 0.83 | 23.861 | 23.871 |
| 100k | 80.16 | 59.95 | 0.75 | 37.276 | 37.285 |
| 107k | 86.55 | 68.24 | 0.79 | 42.676 | 42.686 |

- **Same capacity.** Popcorn fits exactly where inmem does at d=50: up to 76k
  at 24 GB and 107k at 48 GB; over budget from 80k / 110k (OOM inside
  Popcorn under the ballast). Peak = inmem + ~10 MiB.
- **Popcorn is 17–25% faster per iteration for n >= 60k** (k=10). At k >= 50
  the order flips (vs_k, n=40k: inmem 9.29 / 9.46 ms vs Popcorn 10.22 /
  10.67 at k=50 / 100; k=10: 13.53 vs 10.34): our inmem's slowness at k=10
  is the atomic contention described in the 2026-12-06 sections.
- **At d >= 512 Popcorn needs 2x K.** vs_d (n=40k): Popcorn peak 5.98 GiB
  for d <= 256, **12.0–12.4 GiB for d >= 512** (a second n x n buffer,
  `cudaMalloc(&d_B_tmp, n*n)` at `kernels.cuh:605`); inmem stays at 6.0–6.4.
  Consequence on real data: **MNIST does not fit 24 GB for Popcorn** (needs
  27.0 GiB; OOM at that malloc) while our inmem runs it in 13.6 GiB.
- vs_d, n=40k, k=10: Popcorn 10.2–10.8 ms at every d except two noisy medians
  (d=26 15.6, d=57 13.5; mins 10.3–10.4); inmem 11.7–18.9.

### FlashKKM vs S3 (both recompute K, never store it)

vs_n, d=50, k=10, 48 GB (`iter_ms_mean`, ms):

| n | 10k | 20k | 40k | 60k | 80k | 100k | 110k | 150k | 160k | 215k |
|---|---|---|---|---|---|---|---|---|---|---|
| S3 | 0.70 | 2.57 | 10.14 | 22.85 | 38.96 | 60.66 | 74.57 | 135.93 | 155.19 | 278.32 |
| FlashKKM TF32 | 1.63 | 5.05 | 16.99 | 36.36 | 63.52 | 98.55 | 118.91 | 219.49 | 249.71 | 450.54 |
| Flash / S3 | 2.33 | 1.97 | 1.68 | 1.59 | 1.63 | 1.62 | 1.59 | 1.61 | 1.61 | 1.62 |

FlashKKM memory 0.012–0.133 GiB vs S3 0.007–0.151 GiB; both run every n at
both budgets.

vs_d, n=40k, k=10, 48 GB (`iter_ms_mean`, ms):

| d | 2 | 8 | 16 | 32 | 50 | 64 | 100 | 128 | 256 | 512 | 737+ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S3 | 1.95 | 1.97 | 3.27 | 6.11 | 10.12 | 11.54 | 18.37 | 22.53 | 45.10 | 103.96 | 188–1210 |
| Flash TF32 | 15.57 | 15.69 | 15.59 | 15.90 | 17.12 | 17.16 | 25.29 | 25.41 | 36.17 | error | error |
| Flash FP16 | 15.78 | 15.81 | 15.84 | 15.58 | 15.72 | 15.93 | 16.99 | 17.14 | 25.04 | 36.18 | error |

- **S3 is faster than FlashKKM up to d ≈ 64** (S3 / FP16 = 0.72 at d=64,
  1.08 at d=100; S3 / TF32 = 0.67 at 64, 0.73 at 100, 0.89 at 128, 1.25 at
  256). FlashKKM's time is flat (~15.6 ms) up to d=64: a floor that does not
  depend on d at this n.
- **FlashKKM d limit on sm_86 (measured):** TF32 runs d <= 256, fails at
  512; FP16 runs d <= 512, fails at 737 (`flash_E_kernel launch failed:
  invalid argument`, immediately). So no FlashKKM on MNIST (780) or CIFAR-10
  (3072). Not bugs; recorded as `error`. *Superseded 2026-12-22:* the cause
  is Popcorn's 3-stage variant exceeding 99 KB of shared memory;
  `POPCORN_FLASH_STAGES=2` runs every d (see that section).
- **FlashKKM's clustering differs** where TF32/FP16 rounding flips labels:
  final objective 5.27e5 vs 7.47e5 (all FP32 strategies) at vs_d d=8;
  4.17e7 vs 3.94e7 at vs_k k=50; on Acoustic 3.14e6 vs 2.49e6 (k=10).
  Elsewhere within ~1e-4. Its times are for a different trajectory there.

### Real datasets: all strategies, 48 GB (`datasets.json`)

`iter_ms_mean`, ms, median of 3 (our S-only medians, `s_ms_med`, in
parentheses for k=10):

| dataset (n x d) | k | inmem | S1 | S2 | S3 | Popcorn | FlashKKM TF32 | fastest |
|---|---|---|---|---|---|---|---|---|
| Letter (10500 x 16) | 10 | 1.13 (1.06) | 1.35 (1.28) | 11.56 (11.45) | **0.32** (0.24) | 1.51 | 1.73 | S3 |
| | 50 | 0.74 | 1.04 | 11.50 | **0.41** | 1.85 | 1.73 | S3 |
| | 100 | 0.77 | 1.12 | 11.54 | **0.51** | 1.66 | 1.74 | S3 |
| Acoustic (78823 x 50) | 10 | 44.52 (43.47) | 56.10 (55.37) | 511.3 (511.2) | **37.90** (37.77) | 39.36 | 62.00 | S3 |
| | 50 | **36.86** | 55.56 | 508.0 | 39.33 | 39.59 | 80.26 | inmem |
| | 100 | **36.82** | 59.80 | 508.3 | 40.82 | 40.42 | 82.50 | inmem |
| MNIST (60000 x 780) | 10 | 37.19 (38.08) | 40.13 (40.80) | 302.0 (302.0) | 502.2 (501.9) | **23.41** | error (d) | Popcorn |
| | 50 | **21.17** | 32.22 | 298.5 | 499.8 | 23.42 | error | inmem |
| | 100 | **21.17** | 34.84 | 298.8 | 515.0 | 23.49 | error | inmem |
| CIFAR-10 (50000 x 3072) | 10 | 20.15 (19.18) | 24.36 (23.40) | 211.6 (211.3) | 1916.7 (1916.9) | **16.39** | error (d) | Popcorn |
| | 50 | **15.34** | 22.99 | 209.7 | 1951.7 | 16.12 | error | inmem |
| | 100 | **16.04** | 25.35 | 210.4 | 2022.7 | 16.58 | error | inmem |

Peak GPU GiB (k=10): inmem 0.41 / 23.16 / 13.59 / 9.89, S1 0.28 / 12.19 /
7.33 / 5.61, S2 0.19 / 0.21 / 0.37 / 0.76 (+ pinned host 0.28 / 12.17 / 7.16
/ 5.03), S3 0.003 / 0.058 / 0.381 / 1.171, **Popcorn 0.42 / 23.17 / 27.01 /
19.21** (Letter / Acoustic / MNIST / CIFAR-10).

**24 GB budget** (`datasets_24g.json`, k=10, 1 rep): inmem over budget on
Acoustic (fits Letter, MNIST, CIFAR-10); **Popcorn over budget on Acoustic
and MNIST** (fits Letter, CIFAR-10 at 19.2 GiB); S1 fits all four. Times
equal the 48 GB ones within 1%.

- Low d (Letter, Acoustic k=10): S3 fastest, with no K stored. Acoustic at
  24 GB: neither inmem nor Popcorn fits; S3 (37.9 ms) is the fastest exact
  option, S1 56.2.
- High d (MNIST, CIFAR-10): storing K wins by 13–126x over S3; S3 vs S2:
  1.66x slower (MNIST), 9.1x slower (CIFAR-10), consistent with the d ≈ 600
  S3/S2 crossover.
- Cross-day reproducibility: Acoustic and MNIST S times today (GPU 9) vs
  2026-12-06 (GPU 3, `datasets_20261206_letter15k`): all four strategies
  within 1.5%.
- **Popcorn's objective on Acoustic is wrong**: 2.77e5 at k=10 (ours and
  the CPU reference 2.49e6) and **negative** at k=50 / 100 (−7.2e5, −8.8e5;
  impossible, the objective is a sum of squared distances). **Cause found
  (2026-12-07 evening, see "Popcorn objective: 32-bit index overflow"
  below): a uint32 overflow when Popcorn reads K's diagonal for n > 65,536.
  It shifts only the reported objective, not the clustering, and costs no
  time.** On Letter, MNIST and CIFAR-10 its objective is within the spread
  among our own four strategies (largest: CIFAR-10 k=100, Popcorn 8.80098e9
  vs inmem 8.79896e9 = 2.3e-4, S1 8.80102e9).

**New Letter (n=10500) vs the overnight file (n=15000), S ms, k=10:** inmem
1.94 → 1.06, S1 2.39 → 1.28, S2 21.7 → 11.45, S3 0.473 → 0.242; ratios
0.51–0.55 against (10500/15000)^2 = 0.49. S3 stays 4.4x faster than inmem
(was 4.1x). The overnight Letter numbers must not be quoted; these replace
them.

### Popcorn objective: 32-bit index overflow (analysis, no new runs)

Done 2026-12-07 ~19:30 on gpu7, CPU only (Python over `data/acoustic.kkm1`
and the existing reports). Popcorn source: `.popcorn/src-78dc203`,
unmodified (`git status` clean).

**The pattern.** Popcorn's in-memory objective, against our inmem's, over
every existing run (vs_n, vs_d, vs_k, datasets):
- n ≤ 60,000: within 1e-7 to 8e-6, every config and rep.
- **n ≥ 76,000 (vs_n 76k, 80k, 100k, 107k; Acoustic 78,823): off by 110–290%.**
  The threshold is n^2 > 2^32, i.e. n > 65,536.
- FlashKKM (no n x n matrix) stays within 3e-4 up to n = 215k. So the error
  belongs to the stored-K path, not to the data or to fp32 cancellation.
  At Acoustic's scale (diagonal sum 1.69e8 vs objective 2.49e6), fp32
  summation error is of order 1e2, far from the 2.2e6 observed.

**The bug.** `copy_diag_scal` (`src/kernels/distances.cu:442`) reads
`d_M[(tid*n) + tid]` with `tid` a `uint32_t` and `n` an `int`. The product
is computed in 32 bits and wraps once `tid*n >= 2^32`. For n = 78,823 every
row from 54,489 on (24,334 rows, 31%) gets a K entry from a wrapped position
instead of K_ii. That vector is used only for `kernel_diag_sum`
(`src/kmeans.cu:454`), the constant `sum_i K_ii` added to the reported
score (`:567`). `compute_distances_popcorn_spmv` takes it as a parameter but
never reads it, and the argmin works on the distances without K_ii, which
is the same for every cluster of a point anyway. The diagonal is computed
once before the loop.

**Check: the bug predicts the printed numbers.** Recomputing the wrapped
reads on the CPU (`K = (x.y + 1)^2`, fp64) gives a diagonal sum of 1.67092e8
against the true 1.69307e8, a shift of −2.21514e6. Our inmem objective plus
that shift vs what Popcorn printed (3 reps, 48 GB):

| k | ours | ours + shift | Popcorn printed |
|---|---|---|---|
| 10 | 2,491,880 | 276,746 | 276,735 / 276,687 / 276,735 |
| 50 | 1,491,430 | −723,704 | −723,441 / −722,929 / −722,625 |
| 100 | 1,330,080 | −885,057 | −883,233 / −882,673 / −885,057 |

The residuals (at most 2.4e3) are 1e-5 of the ~1.7e8 terms being summed:
fp32 reduction noise.

**Consequences.**
- Popcorn's **timings stand**: the bug is in a one-off reduction before the
  loop.
- Its **clustering is very likely the same as ours.** The objective agrees
  once the shift is removed. The labels were not compared:
  `popcorn::fit` returns them (`Result::labels`, `popcorn_api.hpp:51`) but
  our `popcorn_bench` does not write them. Writing them out would turn this
  into a measurement (one Acoustic or n ≈ 70k run).
- Report: quote Popcorn's corrected objective, or ours, for n > 65,536, and
  cite the bug. It is an upstream bug in Popcorn's pinned commit, not in our
  driver; Popcorn stays unpatched.
- The earlier note in this file ("fp32 cancellation ... likely cause" and
  "Popcorn writes no labels") is superseded by this subsection.

### Same clustering on Letter (n=10500) and CIFAR-10 (`kkm --check`)

`results/check_datasets_20261207/`, k=10, 48 GB, `--threads 32`, GPU 4
(foreign 0%). Host load 46–130 (irrelevant: correctness only).

| dataset | inmem | S1 | S2 | S3 |
|---|---|---|---|---|
| Letter (label agreement / objective rel diff) | 1.000000 / 1.4e-7 | 1.000000 / 2.8e-7 | 1.000000 / 2.8e-7 | 1.000000 / 1.2e-8 |
| CIFAR-10 | 0.994280 / 1.4e-5 | 0.999740 / 1.9e-5 | 0.998900 / 2.5e-5 | 0.999000 / 2.5e-5 |

All 8 exited 0. CIFAR-10 agrees less well (99.43–99.97% of labels) than the
other datasets (>= 99.95%): with d=3072 the fp32 dot products carry more
rounding, so more near-tied points flip. Objective still within 2.5e-5.

### Same-session check of our inmem / S3 (phase 6)

The inmem / S3 columns in the vs_n / vs_d / vs_k tables above are the
2026-12-06 runs (GPU 3). Phase 6 reran them on the same grids, 03:43–04:12,
**GPU 5** (foreign 0% before the batch; none contended), into
`results/same_session_20261207/{vs_n,vs_d,vs_k}` (264 runs: 231 ok, 33
over_budget = the inmem limits again). Today's / 2026-12-06 S time: **inmem
0.998–1.026 (median 1.015–1.017), S3 0.989–1.016 (median 1.000–1.002)**
over all 37 + 34 + 6 configurations. So the ratios above hold with
same-session numbers: Popcorn / inmem (`iter_ms_mean`) 0.74–0.81 for n >=
60k (vs_n), 0.56–0.87 across d except d=26 (1.20, Popcorn's noisy median),
1.10 / 1.13 at k = 50 / 100; FlashKKM TF32 / S3 1.59–2.32 (vs_n), FP16 / S3
1.38 at d=64, 0.92 at d=100, 0.35 at d=512. `runs.csv` for these three
directories could not be written (NFS quota, see below); regenerate with
`scripts/collect.py`.

### CPU baseline on the datasets (OpenMP, 64 threads, k=10)

First attempt, 03:34–03:42 (phase 5d): **discarded**. Host load 102–135 on
128 hardware threads before the runs (other users plus our CIFAR-10 check);
rep spread up to 97% (Letter 3.2 / 9.3 / 15.3 ms). Kept in
`results/datasets_cpu_hostload_20261207/`.

Rerun (phase 7, `results/datasets_cpu/`): `phase7.sh` waited for 1- and
5-min host load both < 32, checking every 10 min. **It never dropped below
~30 between 04:13 and 12:33**; it started at 12:43 at load 27.0 / 29.8.
`host_load_before` of the later reps reads 101–133 because the 1-min average
includes our own previous 64-thread run; foreign load was ~30 throughout
as far as can be told. Placeholder held on GPU 8 (no GPU work). Rep spread
7–24%. *Final candidate, with that caveat* (cpu_threads on 2026-12-06 ran at
load 5–9).

| dataset | CPU iter ms (median of 3) | CPU build K (s) | CPU total (s) | best GPU iter ms | GPU total (s) | iteration speedup | end-to-end speedup |
|---|---|---|---|---|---|---|---|
| Letter | 2.95 | 0.23 | 0.40 | S3 0.311 | 0.16 | 9.5x | 2.6x |
| Acoustic | 199.1 | 14.5 | 21.5 | S3 38.05 | 1.42 | 5.2x | 15x |
| MNIST | 116.3 | 33.2 | 37.7 | inmem 38.29 (Popcorn 23.4 mean) | 2.08 | 3.0x | 18x |
| CIFAR-10 | 79.9 | 87.2 | 90.7 | inmem 19.35 | 2.45 | 4.1x | 37x |

Iteration = `iter_ms_med` (S + assignment, iterations 2..30); total =
`total_ms` (load excluded; at Letter's size `total_ms` is dominated by host
overhead, see 2026-12-06). The CPU stores the full K in host RAM (built
once, double accumulation), so its iteration cost follows n^2 (Acoustic >
MNIST > CIFAR-10) and its setup follows n^2 d. Objectives equal the GPU
strategies' (Acoustic 2.49187e6, MNIST 3.52838e8, Letter 63337.7, CIFAR-10
1.08784e10).

### Incidents

- **NFS write failures at ~12:55.** After phase 7, writes to
  `/home_nfs/yclai` started failing with `ENOSPC` above ~256 KB (`df` shows
  1.8 TB free on the volume, so most likely a per-user quota; `yclai`'s NFS
  home holds ~34 GB, of which miniconda3 18 GB, pip_cache 2.8 GB). Every run
  report had already been written (all reported ok). Only the three phase-6
  `runs.csv` failed (truncated, deleted). Nothing was deleted to free space.
  Free some space before the next campaign. **Update 18:38:** writes work
  again (a 4 MB test write succeeded); the three phase-6 `runs.csv` were
  regenerated with `scripts/collect.py` (vs_n 144 runs, vs_d 102, vs_k 18).
- Phase 5's first launch waited forever: its `pgrep -f` wait matched the
  launching shell's own command line. Killed and relaunched without the wait
  (03:16); no runs affected.

---

## 2026-12-07 — S2 copy/compute overlap (A6000 ablation + 4070 Ti nsys) — *final candidate*

The proposal promises S2's copy/compute overlap. Measured in two ways: a timing
ablation on the A6000 (`--s2-mode`), and Nsight Systems timelines on the
A6000 and the 4070 Ti.

- nsys 2022.1 on gpu7 does not work (see the roofs section), but nsys
  2025.6.3 works. It comes from NVIDIA's CUDA 13.2 redist, verified against
  the sha256 in `redistrib_13.2.0.json`, in
  `/home_nfs/twchou/nsys/.../target-linux-x64/nsys`.
- Run it with `TMPDIR=/home_nfs/twchou/tmp` and `-t cuda --sample=none
  --cpuctxsw=none`.

**Build.** `e018546` plus the uncommitted S2 change (up-front host budget
check, `--s2-mode`, `s2_chunk_bytes`): `git diff HEAD -- src | sha1sum` =
`076bdec2`. This equals commits `9d5fb31` and `03ab4b4` on
`fix/s2-budget-overlap`. `test_kkm` on gpu7: 5187 checks, 0 failed.

**Result in one line.** With nbuf=3, every accumulation kernel runs under a
tile copy, and the copy engine is never idle. S2 is 5–6% slower than
copies alone only because the copies run 5% slower while kernels run
alongside them.

**A6000 timeline (nsys).**
- Setup: gpu7 GPU 2, 12:14–12:15 (+08), foreign utilization 0–1% before,
  host load 103–188.
- Workload: n=40k, d=50, k=10, nbuf=3, 5 iterations.
- Analysis: `scripts/s2_timeline.py`; medians over iterations 2–5.

| run | S span ms | copy busy ms | kernel busy ms | hidden share | copy engine busy | H2D GB/s |
|---|---|---|---|---|---|---|
| full pipeline | 138.04 | 137.82 | 15.59 | **0.995** | 99.8% | 25.55 |
| copies only (`--s2-mode 1`) | 130.65 | 130.60 | – | – | 99.9% | 26.97 |
| nbuf=1 (added 2026-12-08) | 146.40 | 130.51 | 15.50 | 0.000 | 89.2% | 26.99 |

- nbuf=1 run (2026-12-08, for the report's timeline figure): gpu7 GPU 8,
  22:30 (+08), foreign utilization 0% / 18 MiB before and after, host load
  29–33. Same binary as the nbuf=3 runs (gpu7 `bin/kkm` of 2026-12-07
  12:14, build `076bdec2`), same nsys and flags, `--nbuf 1`. Log:
  `results/nsys_a6000/a6000_s2_n40000_nbuf1.log`. With one buffer nothing
  overlaps: span = copy busy + kernel busy (146.40 ≈ 130.51 + 15.50), the
  copy engine idles 10.8% of the S phase, and each copy runs at the
  undisturbed 27.0 GB/s. The ablation's nbuf=1 full / copies-only ratio at
  n=40k (1.121) matches 146.40 / 130.65 = 1.121.
- In the full pipeline the copies are back to back: gaps total 0.14 ms per
  iteration, median 2.6 µs.
- Each copy runs at 25.0–26.6 GB/s (median 25.5) when kernels run next to
  it, against 27.0 GB/s with no kernels.
- The cause of the slowdown (device-memory or interconnect contention from
  the kernels) is not established; we have no counters for it.
- Figure: `plots/s2_timeline_a6000_nbuf3.png`; in the report, Fig. 3
  (pgfplots, nbuf=3 vs nbuf=1, `report/figures/s2_timeline.tex`).
- Raw: `results/gpu7/nsys/` on dev-01, and gpu7
  `~/NYCU_PP-Final-Project/results/nsys/`.

**A6000 ablation (timing only, no profiler).**
- Setup: gpu7, **GPU 2** for every run (`run_sweeps.sh`, placeholder held),
  2026-12-07 11:47–12:00 (+08).
- Load: foreign utilization 0% before all 36 runs, none contended. Host load
  125–232.
- Workload: spec `s2_overlap.json`, d=50, k=10, 24 GB, 30 iterations, 3 reps.
  Rep spread ≤ 0.8%.
- Modes: `s2_mode` 0 = full pipeline, 1 = H2D copies only, 2 = accum kernels
  only. Median S ms:

| n | nbuf | full | copies only | kernels only | full / copies |
|---|---|---|---|---|---|
| 40k | 1 | 147.2 | 131.3 | 18.8 | 1.121 |
| 40k | 3 | 138.4 | 131.4 | 13.7 | 1.054 |
| 100k | 1 | 871.9 | 776.4 | 104.2 | 1.123 |
| 100k | 3 | 822.4 | 775.9 | 84.0 | 1.060 |

- Copies alone run at 26.8 GB/s: 20.81 GB per iteration at n=100k in
  775.9 ms (derived). That is the measured `B_pcie` (26.25 GB/s).
- The full pipeline with nbuf=3 runs at 25.3 GB/s.
- nbuf=3 is 5.7% faster than nbuf=1 at n=100k. With nbuf=1 nothing
  overlaps: full ≈ copies + kernels.
- **Do not read (copies + kernels − full) / kernels (≈ 0.45 at nbuf=3) as
  the overlap.** The timeline shows the kernels are fully overlapped; that
  formula counts the copy slowdown as unhidden kernel time.
- Raw: `results/gpu7/s2_overlap/` on dev-01 (with `runs.csv`), and
  `~/NYCU_PP-Final-Project/results/s2_overlap/` on gpu7.

**4070 Ti timeline (nsys).**
- Setup: PC (WSL2, RTX 4070 Ti, util 3% before), same binary (gpu7's sm_86
  build), nsys 2025.6.3 from NVIDIA's CUDA 13.2 redist in the PC's
  project-local `.nsys/`.
- Workload: n=40k, d=50, k=10, 5 iterations. Script: `scripts/s2_timeline.py`
  on the `cuda_gpu_trace` CSV; medians over iterations 2–5.

| nbuf | S span ms | copy busy ms | kernel busy ms | overlap ms | hidden share | copy engine busy | link GB/s |
|---|---|---|---|---|---|---|---|
| 3 | 167.0 | 166.8 | 15.0 | 14.9 | **0.992** | 99.9% | 21.1 |
| 1 | 181.7 | 164.0 | 13.5 | 0.0 | 0.000 | 90.3% | 21.5 |

- With 3 buffers the copy engine never waits: tile copies run back to back,
  and every accumulation kernel runs under the next copy.
- Figures: `plots/s2_timeline_nbuf3.png` and `plots/s2_timeline_nbuf1.png`
  (git-ignored; regenerate with `uv run --with matplotlib
  scripts/s2_timeline.py <csv> --plot <png>`).
- Raw: `results/pc/nsys/` on dev-01 (`.nsys-rep` and CSV).

**S2 host budget fix.**
- S2 now checks the whole pinned triangle against the host budget before
  pinning anything.
- Test (`test_budget`): with a 16 MiB host budget and 1 MiB chunks, the
  previous code pinned 16,384,000 B before failing. The new code pins 0 B.
- The n=500k run that pinned 293 GiB on 2026-12-06 would now exit
  `over_budget` immediately.

---

## 2026-12-06 — Cost model and selector vs the A6000 sweeps (analysis, no new runs) — *final candidate*

Host: the PC (WSL), stdlib Python only; no GPU used. Input: the
2026-12-06 gpu7 `runs.csv` files below (`results/gpu7/`). Build of the
analysed runs: see their sections. Calibrated profile written to
`experiments/a6000_measured.json` (B_gpu 481.3 GB/s from inmem, B_pcie
25.51 GB/s from s2, F_eff per d from s3; all from `vs_d`, n=40k, k=10).

```bash
python3 scripts/costmodel.py calibrate results/gpu7/vs_d/runs.csv --name a6000_measured -o experiments/a6000_measured.json
python3 scripts/costmodel.py validate results/gpu7/vs_n/runs.csv --machine experiments/a6000_measured.json
python3 scripts/costmodel.py select results/gpu7/{vs_n,datasets,vs_k}/runs.csv --machine experiments/a6000_measured.json
```

**Validate on the held-out `vs_n`** (measured / predicted S time, median
(range)): calibrated profile — inmem 0.96 (0.88–1.02, 13 configs), s1 1.13
(1.08–1.31, 17), s2 1.00 (0.98–1.01, 24), s3 0.96 (0.95–1.00, 24). Proposal
constants (`--machine a6000`) — 1.35, 1.60, 1.03, 1.17. Feasibility (fits ↔
ran ok) 96/96 with either. Memory model exact for inmem/s1/s2; s3 peak is
3–64 MB above the model (sort/plan buffers, partial S).

**Selector** (calibrated profile): `vs_n` 24/24 (trivial: s3 always best at
d=50), `datasets` 6/6, **`vs_k` 1/3**: at k=50 and 100 it picks s3 but
in-memory is faster (regret 18.2%, 27.9%). Cause: B_gpu was calibrated at
k=10 (481 GB/s), but in-memory reaches ~700 GB/s at k >= 50 (atomic
contention, see the in-memory section). A useful selector needs a
k-dependent B_gpu. Quoted in the report draft (`report/main.tex`, §5.3).

---

## 2026-12-06 — A6000 (gpu7): crossovers, large n, real-data check — *final candidate*

**Setup.** gpu7, **GPU 3** for every run (`run_sweeps.sh`, placeholder
held); foreign utilization 0% before every run (one check run: 1%); none
contended. 03:10–04:40 (+08); host load 4–26. Build `a3d8b1b` + the
uncommitted default switch (`KKM_GIT = "a3d8b1b-dirty (diff 67220eff:
default s3 v3)"`), CUDA 12.4. 30 iterations, seed 1, 3 reps, 48 GB budget.
Specs `xover_inmem.json` (120 runs), `xover_s2.json` (48), `xover_k50.json`
(60), `large_n.json` (12 runs; see "Discarded"). Rep spread <= 10% for every
configuration.

**S3 vs in-memory, k=10** (n=40k; S ms):

| d | 64 | 68 | 72 | 76 | 80 | 84 | 88 | 92 | 96 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| in-memory | 12.59 | 12.70 | 13.39 | 14.75 | 13.27 | 12.71 | 12.65 | 15.48 | 12.73 | 11.56 |
| S3 | 11.44 | 12.82 | 12.62 | 14.24 | 14.05 | 15.59 | 15.46 | 16.93 | 16.78 | 18.28 |
| S3 / in-mem | 0.91 | 1.01 | 0.94 | 0.97 | 1.06 | 1.23 | 1.22 | 1.09 | 1.32 | 1.58 |

**At k=10 the crossover is a band, d ≈ 64–80:** the two are within ±6%
there; S3 is consistently slower from d=84 (log-linear interpolation of the
first sign change: 67.6). In-memory's time jumps 11.6–15.5 ms with the label
pattern of each synthetic dataset (atomic contention, see the in-memory
section), so no sharper statement is honest.

**S3 vs in-memory, k=50** (n=40k; S ms):

| d | 16 | 24 | 32 | 36 | 40 | 44 | 48 | 52 | 56 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|
| in-memory | 9.10 | 9.10 | 9.10 | 9.10 | 9.10 | 9.10 | 9.10 | 9.11 | 9.10 | 9.11 |
| S3 | 3.40 | 4.90 | 6.41 | 7.85 | 7.82 | 9.23 | 9.21 | 10.68 | 10.74 | 12.20 |
| S3 / in-mem | 0.37 | 0.54 | 0.70 | 0.86 | 0.86 | 1.01 | 1.01 | 1.17 | 1.18 | 1.34 |

**At k=50 the crossover is sharp: d ≈ 43** (S3 14% faster at d=40, 1%
slower at 44). In-memory is flat at 9.10 ms (no atomic contention with 50
clusters: 702 GB/s). The 2026-12-06 estimate "≈ 46 at k >= 50" (derived from
2F/B) was close. S3 time comes in equal pairs (36 = 40, 44 = 48, 52 = 56):
v3 pads d to a multiple of 4 and the kernel consumes d in slabs of 8, so
d is effectively rounded up to a multiple of 8.

**S3 vs S2** (n=40k, k=10; S ms):

| d | 512 | 544 | 576 | 608 | 640 | 672 | 704 | 737 |
|---|---|---|---|---|---|---|---|---|
| S2 | 137.97 | 137.67 | 137.83 | 137.77 | 137.41 | 138.01 | 137.41 | 138.26 |
| S3 | 103.67 | 125.51 | 132.92 | 140.52 | 160.98 | 162.53 | 181.08 | 188.09 |
| S3 / S2 | 0.75 | 0.91 | 0.96 | 1.02 | 1.17 | 1.18 | 1.32 | 1.36 |

**Crossover d ≈ 597** (S3 4% faster at 576, 2% slower at 608). Predicted
737 from `F_eff / B_pcie`; S3's throughput falls above d=512 (row tiles
miss the 6 MB L2), which moves it earlier.

**Crossover summary (measured):**

| | proposal predicted | measured |
|---|---|---|
| S3 faster than in-memory, k=10 | d < 57 | d < ≈ 64–80 (tie band) |
| S3 faster than in-memory, k=50 | d < 57 | d < ≈ 43 |
| S3 faster than S2 | d < 737 | d < ≈ 597 |

**Large n** (d=50, k=10; `large_n.json`):

| n | S3 S ms | S3 TFLOP/s | S3 GPU GiB | S2 S ms | S2 GPU GiB / pinned host GiB | S2 setup |
|---|---|---|---|---|---|---|
| 300k | 546.7 | 16.46 | 0.210 | 7263.8 | 0.258 / 169.9 | 217 s |
| 500k | 1541.7 | 16.22 | 0.350 | not run | (would exceed the host budget) | |
| 1M | 6385.0 | 15.66 | 0.700 | not run | | |

S3 keeps 15.7–16.5 TFLOP/s to n=1M in under 1 GiB of GPU memory; a full
30-iteration clustering at n=1M takes 193 s end to end. S2 at n=300k is
13.3x slower than S3 and still PCIe-bound (2n^2 B / S = 24.8 GB/s).

**Same clustering on the real datasets** (`kkm --check`: the CPU reference in
double precision runs the same 30 iterations; `--threads 32`, 48 GB;
`results/gpu7/check_datasets/`):

| dataset | in-memory | S1 | S2 | S3 |
|---|---|---|---|---|
| Letter (label agreement / objective rel. diff) | 1.000000 / 6.2e-7 | 0.999600 / 2.3e-6 | 0.999600 / 2.3e-6 | 1.000000 / 2.9e-8 |
| Acoustic | 0.999683 / 4.5e-6 | 0.999975 / 2.1e-7 | 0.999962 / 2.4e-7 | 0.999543 / 6.7e-6 |
| MNIST | 0.999783 / 1.9e-7 | 0.999717 / 5.4e-8 | 1.000000 / 6.3e-8 | 1.000000 / 6.3e-8 |

Every strategy agrees with the double-precision reference on >= 99.95% of
labels after 30 iterations, objective within 6.7e-6. The few differing labels
are points almost equidistant from two clusters, where fp32 vs double
rounding decides the argmin; they are not systematic. All 12 exited 0.

**Discarded / stopped.** The first `large_n` launch (phase 3) ran S2 at
n=500k: `HostBudget` is enforced per pinned chunk, not before allocating, so
the run kept pinning towards the 428.6 GiB host budget. It held 293 GiB
(gpu7 available RAM down to 242 GB) after 22 min when we killed it, together
with the sweep, so the n=500k / 1M S2 runs never ran (their 2n^2 B = 466 GiB
and 1.86 TiB exceed the host budget). Memory was back to 541 GB available
within seconds. The remainder ran as phase 3b with S2 restricted to
n=300k. **S2 should check its total pinned size against the budget before
allocating** (reported to the S2 owner); until then do not run S2 above
n ≈ 450k on a shared host.

---

## 2026-12-06 — A6000 (gpu7): S3 sweeps, datasets, CPU scaling, roofline — *final candidate*

**Setup.** gpu7, **GPU 3** for every GPU run (picked by `run_sweeps.sh`,
placeholder held), foreign utilization **0%** and 542 MiB used (our
placeholder) before **every** run; none contended (a second
`--rerun-contended` pass found nothing). 2026-12-06 02:20–02:52 (+08); host
load (1 min) 9–24 during the S3 sweeps, 6–14 during datasets, 5–9 during
cpu_threads. Build: `a3d8b1b` + the uncommitted default switch (reports
record `a3d8b1b-dirty (diff 67220eff: default s3 v3)`), CUDA 12.4, sm_86,
`TMPDIR` on the NFS. 30 iterations, seed 1, 3 reps. Specs: `--only
strategy=s3` of `vs_{k,d,n}.json` (default variant = v3), `datasets.json`
(all strategies, both budgets), `cpu_threads.json`. Counts: vs_k 9, vs_d 51,
vs_n 72 S3 runs ok; datasets 69 ok + 3 over_budget (in-memory, Acoustic,
24 GB); cpu_threads 21 ok. Figures (rendered on gpu7, copied to `plots/`):
`vs_n_24g`, `vs_n_48g`, `vs_d`, `vs_k`, `cpu_scaling`, `roofline` (.pdf and
.png). In-memory / S1 / S2 numbers of the same sweeps are in the section
below.

**vs_d** (n=40k, k=10, 48 GB; S ms; S3 TFLOP/s = 2n^2 d / S):

| d | inmem | s1 | s2 | s3 | s3 TFLOP/s | s3 / inmem | s3 / s2 |
|---|---|---|---|---|---|---|---|
| 2 | 12.11 | 14.68 | 137.66 | 1.80 | 3.55 | 0.15 | 0.013 |
| 4 | 11.53 | 14.53 | 137.40 | 1.80 | 7.10 | 0.16 | 0.013 |
| 8 | 13.30 | 15.96 | 138.07 | 1.82 | 14.07 | 0.14 | 0.013 |
| 16 | 11.60 | 14.36 | 137.53 | 3.17 | 16.14 | 0.27 | 0.023 |
| 26 | 12.64 | 15.16 | 138.01 | 5.87 | 14.17 | 0.46 | 0.043 |
| 32 | 15.26 | 16.86 | 138.31 | 6.05 | 16.91 | 0.40 | 0.044 |
| 50 | 13.39 | 15.56 | 137.82 | 10.07 | 15.89 | 0.75 | 0.073 |
| 57 | 15.26 | 16.97 | 138.29 | 11.42 | 15.97 | 0.75 | 0.083 |
| 64 | 12.70 | 15.03 | 137.98 | 11.45 | 17.88 | **0.90** | 0.083 |
| 100 | 11.67 | 14.34 | 140.47 | 18.33 | 17.45 | **1.57** | 0.131 |
| 128 | 11.67 | 14.36 | 137.97 | 22.42 | 18.27 | 1.92 | 0.163 |
| 256 | 12.80 | 15.14 | 137.79 | 45.07 | 18.17 | 3.52 | 0.327 |
| 512 | 13.47 | 15.63 | 138.14 | 103.87 | 15.77 | 7.71 | **0.752** |
| 737 | 15.14 | 16.78 | 140.23 | 188.07 | 12.54 | 12.43 | **1.341** |
| 1024 | 18.73 | 19.53 | 141.50 | 320.23 | 10.23 | 17.10 | 2.263 |
| 2048 | 14.06 | 15.99 | 138.04 | 768.26 | 8.53 | 54.66 | 5.566 |
| 3072 | 14.09 | 16.02 | 138.03 | 1210.51 | 8.12 | 85.93 | 8.770 |

**vs_n** (d=50, k=10; S3 S ms; identical at 24 and 48 GB within 4%, 24 GB
shown): 10k 0.63, 20k 2.43, 40k 10.08, 60k 22.62, 76k 35.74, 80k 38.77,
100k 60.49, 107k 69.15, 110k 74.38, 150k 135.57, 160k 154.73, 215k 277.73.
**15.9–16.6 TFLOP/s at every n**; S3 / S2 = 0.060–0.076 (13–17x faster);
S3 / in-memory = 0.74–0.84 wherever in-memory fits. S3 runs every n with
<= 31 MB of device memory.

**vs_k** (n=40k, d=50; S ms): S3 10.00 / 10.80 / 11.75 at k = 10 / 50 / 100
(in-memory 13.39 / 9.11 / 9.12; S2 ~137). S3 grows 17% from k=10 to 100
(epilogue: more cluster segments per column tile); at k >= 50 in-memory is
faster at d=50 (its atomics stop colliding, see below).

**Real datasets** (`datasets.json`, k=10; S ms, median of 3; libSVM scaled
versions, `tools/fetch_datasets.sh`):

| dataset | n | d | inmem 24 / 48 GB | s1 | s2 | s3 | s3 vs best other |
|---|---|---|---|---|---|---|---|
| Letter | 15000 | 16 | 1.94 / 1.94 | 2.39 | 21.7 | **0.47** | 4.1x faster than inmem |
| Acoustic | 78823 | 50 | **over budget** / 43.1 | 55.1 | 511 | **37.5** | 1.15x faster than inmem (48 GB); 1.47x faster than S1 at 24 GB |
| MNIST | 60000 | 780 | **37.5** / 37.6 | 40.4 | 302 | 502 | 13.4x slower than inmem, 1.66x slower than S2 |

All three line up with the synthetic vs_d crossovers (Letter and Acoustic
below d ≈ 68, MNIST above d ≈ 600). Acoustic is the motivating case: at
24 GB the full K does not fit, and S3 is the fastest exact option at either
budget. `total_ms` (end-to-end) is **not** usable at this scale: it varies
160–910 ms between reps of identical runs whose per-iteration times agree
within 1% (host-side overhead dominates; S3 Letter = 30 x 0.55 ms of
iterations). Quote iteration or S times.

**Crossovers (measured, derived by linear interpolation in d):**
- **S3 vs in-memory: d* ≈ 68** (S3 faster at d <= 64, slower from d=100).
  The proposal predicted 57 from `2 F_eff / B_gpu` with assumed `F_eff =
  19.35` and `B_gpu = 679.35`. With the attained rates, ~16 TFLOP/s for S3
  and ~480 GB/s for in-memory at k=10, the same formula gives 2 x 16 / 0.48
  ≈ 67: **the model holds; the inputs were off in opposite directions**.
  Because in-memory's rate depends on k (480 GB/s at k=10, 702 at k=50), the
  crossover moves to ≈ 2 x 16 / 0.70 ≈ 46 at k >= 50 (derived).
- **S3 vs S2: d* ≈ 600** (0.75 at d=512, 1.34 at d=737). Predicted 737 from
  `F_eff / B_pcie`; with the attained 24.9 GB/s and 15–16 TFLOP/s at
  d=512, ≈ 630; the earlier crossing comes from S3's throughput falling
  above d=512.
- **Effective `F_eff` for the cost model:** **15.9–16.6 TFLOP/s at d=50**
  (all n), 16–18 for d = 16–256, 15.8 at d=512, 12.5 at d=737, 8–10 at
  d >= 1024 (= 47–54% of the measured 33.77 TFLOP/s FMA roof up to
  d=256). Replaces the assumed 19.35 once you sign off on this section.

**Roofline** (`scripts/roofline.py results/vs_d results/vs_n results/vs_k
-o plots/roofline.pdf`; roofs from the hwbench section, byte model in the
script's docstring):
- S3 sits at 64 flop/B (row tiles do not fit L2, d >= ~330 on this card) to
  2500–8600 flop/B (they fit), right of both ridge points (DRAM 47, L2 ~15
  flop/B): **compute-bound by the model everywhere**, yet attains ~50% of
  the FMA roof, falling to 25% at d >= 1024. The gap is inside the SM
  (latency hiding, issue), not memory: consistent with the 4070 Ti counters
  and the case for the `cp.async` pipeline (not implemented).
- S3 at d = 2–8 attains 3.5–14 TFLOP/s: the per-pair epilogue ((x.y+1)^2,
  cluster add), not counted in 2n^2 d, dominates at tiny d.
- In-memory at 0.25 flop/B attains 478 GB/s (k=10) to 702 GB/s (k>=50) =
  67–98% of the 713 GB/s DRAM read roof; S2 at 0.5 flop/B on the PCIe roof
  attains 23.2 GB/s (95% of 24.9 at large n); S1 attains only 206–232 GB/s of
  the bytes it stores (it reads its triangle for two accumulations).

**CPU OpenMP scaling** (`cpu_threads.json`, n=20k, d=50, k=10, iteration
ms; host load 5–9, not quiet; 2 x 32 cores, 2 NUMA nodes, SMT 2):

| threads | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| ms | 243.5 | 123.5 | 70.6 | 53.2 (35.2–53.3) | 27.4 | 14.7 | 12.6 |
| speedup | 1.00 | 1.97 | 3.45 | 4.58 | 8.88 | 16.5 | 19.3 |
| efficiency | 100% | 99% | 86% | 57% | 56% | 52% | 30% |

The 8-thread point is bimodal (one rep 35 ms, two 53 ms; thread placement
under foreign load); 64 threads span both sockets. For comparison, S3 on
the GPU at the same n=20k, d=50: 2.43 ms per S.

**Open items in the figures (cosmetic, `scripts/plot.py`):** end labels
overlap where lines meet (S1 / in-memory in vs_d; in-memory / S3 in vs_n),
and x tick labels crowd above d=1000.

---

## 2026-12-06 — A6000 (gpu7): S3 default → v3 after the padding check — *final candidate*

**Setup.** gpu7.cplab.cs.nycu.edu.tw. Build: commit `a3d8b1b` (clean) for
the padding check, CUDA 12.4, `make -j16` (sm_86). gpu7's `/` (and `/tmp`)
is **100% full** since this night: nvcc fails with "Failed to preprocess host
compiler properties"; every build and run on gpu7 now uses
`TMPDIR=/home_nfs/yclai/tmp`. Placeholder (`bin/gpu_hold`, 256 MiB) on the
measured card throughout.

**Correctness, padded v3** (GPU 3, idle): `scripts/sanitize_s3.sh 3`,
memcheck / racecheck / synccheck / initcheck x k {10, 300} x d {20, 21}
x P {auto, 3}, n=2100: **32/32, 0 errors, 0 hazards**
(`results/gpu7/sanitizer_a6000_pad/`). Locally (4070 Ti, CUDA 12.4 and
13.2): `test_kkm` 5185 checks, 0 failed, including v3 vs v2 `memcmp` equal
for d in {5, 21, 32, 50} x P in {1, 3}.

**Padding check** (`experiments/a6000_v3pad.json`: s3 v2 vs v3, n x d =
{10k, 40k, 120k} x {2, 3, 26, 50, 57}, k=10, 30 iterations, 5 reps,
`--budget-gb 24`). First attempt on GPU 3 (01:50): another user started a
15 GB job on GPU 3 at ~01:53 despite the placeholder (94–99% util) → **137
of 150 runs flagged contended, discarded** and rerun with
`--rerun-contended` on **GPU 7** (02:06–02:18; another user's idle 30,150 MiB
allocation present, foreign utilization 0% before all 137 reruns; host load
~50–58). The 13 runs kept from the first attempt record `git: unknown`
(detached launch without `KKM_GIT`); the reruns record `a3d8b1b`; same
binary (built once, `a3d8b1b` clean).

| n | d | P | d kernel (v3) | v2 ms (min–max) | v3 ms (min–max) | v3 vs v2 |
|---|---|---|---|---|---|---|
| 10000 | 2 | 2 | 4 | 0.157 (0.157–0.161) | 0.150 (0.150–0.152) | −4.3% |
| 10000 | 3 | 2 | 4 | 0.156 (0.155–0.162) | 0.148 (0.141–0.149) | −5.1% |
| 10000 | 26 | 2 | 28 | 0.404 (0.401–0.405) | 0.387 (0.373–0.389) | −4.3% |
| 10000 | 50 | 2 | 52 | 0.672 (0.670–0.675) | 0.628 (0.626–0.629) | −6.6% |
| 10000 | 57 | 2 | 60 | 0.756 (0.730–0.894) | 0.706 (0.684–0.709) | −6.5% |
| 40000 | 2 | 1 | 4 | 1.868 (1.792–1.869) | 1.803 (1.801–1.804) | −3.5% |
| 40000 | 3 | 1 | 4 | 1.879 (1.875–1.879) | 1.807 (1.804–1.808) | −3.8% |
| 40000 | 26 | 1 | 28 | 6.134 (6.087–6.164) | 5.871 (5.823–5.872) | −4.3% |
| 40000 | 50 | 2 | 52 | 10.801 (10.786–10.882) | 10.072 (9.987–10.077) | −6.8% |
| 40000 | 57 | 2 | 60 | 12.293 (12.280–12.326) | 11.477 (11.421–11.499) | −6.6% |
| 120000 | 2 | 1 | 4 | 16.432 (16.309–16.482) | 16.039 (15.993–16.044) | −2.4% |
| 120000 | 3 | 1 | 4 | 16.514 (16.500–16.607) | 16.082 (15.963–16.095) | −2.6% |
| 120000 | 26 | 1 | 28 | 54.719 (54.468–54.874) | 52.702 (52.673–52.768) | −3.7% |
| 120000 | 50 | 2 | 52 | 98.495 (98.024–98.523) | 88.563 (88.524–88.650) | **−10.1%** |
| 120000 | 57 | 2 | 60 | 112.027 (111.778–112.290) | 100.842 (100.785–100.897) | −10.0% |

**Decision (the strict rule: regression = v3's fastest rep slower than v2's
slowest, anywhere in A, C, D and this check): no regression → default is now
v3.** With padding, v3 is faster in 14 of 15 configurations beyond noise and
within noise in the 15th (n=40k d=2); the earlier d=50 deficit (D, +0.5–1.5%)
became a 6.6–10.1% gain, matching the ~13% estimate for d=50 at n=120k
(−10.1%). Cases A and C (d % 4 == 0, unaffected by padding) were already
v3 >= v2. Change (uncommitted, `git diff HEAD | sha1sum` = `67220eff…`):
`s3_variant = 3` in `src/strategy.h`, `kkm --help`, README table,
CLAUDE.md layout line, comments in `s3_fused.cu` and `test_kkm.cu`.
Later gpu7 runs record `KKM_GIT = "a3d8b1b-dirty (diff 67220eff: default
s3 v3)"`.

---

## 2026-12-06 — A6000 roofs (hwbench, gpu7 GPU 3) — *final candidate*

GPU 3, foreign utilization 0% and 19 MiB used at the start (01:48), our
256 MiB placeholder held; host load ~45–58. Build `a3d8b1b`, CUDA 12.4.
Raw output in `results/phase1.log` on gpu7.

| roof | benchmark | median | notes |
|---|---|---|---|
| FP32 FMA | `hwbench/fma` (8 chains, 504 x 256 threads) | **33.77 TFLOP/s** (33.14–33.78) | SM clock read after the run 1635 MHz (max 2100), 82 W / 300 W. 84 x 128 x 2 x 1.635 GHz = 35.16 → 96% of peak at that clock; 87% of the nominal 38.71 at 1.8 GHz |
| L2 read | `hwbench/bw_cache`, 1–4 MiB | **2.0–2.35 TB/s** | 8 MiB (> 6 MiB L2): 1.66 TB/s, partly L2 |
| DRAM read | `hwbench/bw_cache`, 16 MiB–1 GiB | **713 GB/s** (712–719) | 93% of the 768 GB/s theoretical |
| DRAM copy | `hwbench/bw_gpu` | 679.6 GB/s | same as the proposal's `B_gpu = 679.35` |

`F_eff = 0.5 F_peak = 19.35` in the proposal remains an *effective* rate for
S3 (taken from the S3 sweeps, not from the FMA roof); the FMA roof is the
roofline's ceiling.

**nsys on gpu7: the installed 2022.1.3 does not work; 2025.6.3 from NVIDIA's
redist does (2026-12-07, see the S2 overlap section).** `nsys` 2022.1.3 (`/opt/nvidia/nsight-systems/
2022.1.3`) with `--trace=cuda --sample=none --cpuctxsw=none` fails with
"Failed to write CUDA config file" and writes no report, also with `TMPDIR`
on the NFS (most likely the full `/tmp`; CPU sampling is also blocked by
`perf_event_paranoid = 4`). On the 4070 Ti PC, nsys 2026.2.1 (HPC SDK 26.5)
traces S2 fine (copies + kernels per stream, `cuda_gpu_trace` CSV):
timelines have to come from the PC.

---

## 2026-12-06 — In-memory / S1 / S2 sweeps on the A6000 (gpu7) — *final candidate*

**Setup.** gpu7, **GPU 3** for all 396 runs (picked by
`scripts/run_sweeps.sh`, placeholder held); foreign utilization **0%** and
memory 542 MiB (our placeholder) before **every** run; none contended.
2026-12-05 23:46 – 2026-12-06 01:20 (+08). Build `e45ea0a-dirty` (the
working tree that became `a3d8b1b`; S1/S2/in-memory code unchanged since
`e45ea0a`). 30 iterations, seed 1, 3 reps; `--only strategy=inmem,s1,s2` of
`experiments/vs_{k,d,n}.json` (S3 runs follow in phase 2). Rep spread
<= 10% for all 114 configurations. Status counts: vs_k 27 ok; vs_d 153 ok;
vs_n 162 ok + 54 over_budget (expected).

**vs_n** (d=50, k=10; S ms, median of reps; effective rates = model bytes /
S time: S2 2n^2 B over PCIe, in-memory 4n^2 B from device memory):

| n | inmem 24 GB | s1 24 GB | s2 24 GB | inmem 48 GB | s1 48 GB | s2 48 GB | S2 GB/s | inmem GB/s |
|---|---|---|---|---|---|---|---|---|
| 10000 | 0.8 | 1.1 | 10.5 | 0.8 | 1.1 | 10.5 | 19.0 | 474 |
| 20000 | 3.2 | 3.9 | 37.1 | 3.2 | 3.9 | 37.0 | 21.6 | 507 |
| 40000 | 13.4 | 15.5 | 138.1 | 13.4 | 16.2 | 138.2 | 23.2 | 478 |
| 60000 | 28.7 | 33.8 | 301.8 | 28.7 | 33.9 | 302.8 | 23.9 | 502 |
| 76000 | 42.3 | 52.0 | 478.1 | 42.3 | 52.1 | 478.8 | 24.2 | 546 |
| 80000 | over | 57.9 | 528.8 | 47.0 | 57.9 | 528.9 | 24.2 | 544 |
| 100000 | over | 94.5 | 818.4 | 79.8 | 94.5 | 818.9 | 24.4 | 501 |
| 107000 | over | over | 932.4 | 85.6 | 104.6 | 934.0 | 24.6 | 535 |
| 110000 | over | over | 985.0 | over | 109.1 | 985.5 | 24.6 | – |
| 150000 | over | over | 1816.3 | over | 204.2 | 1818.6 | 24.8 | – |
| 160000 | over | over | 2059.5 | over | over | 2064.0 | 24.9 | – |
| 215000 | over | over | 3711.7 | over | over | 3714.0 | 24.9 | – |

**vs_d** (n=40k, k=10, 48 GB) and **vs_k** (n=40k, d=50, 48 GB), S ms:

| d | 2 | 4 | 8 | 16 | 26 | 32 | 50 | 57 | 64 | 100 | 128 | 256 | 512 | 737 | 1024 | 2048 | 3072 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inmem | 12.11 | 11.53 | 13.30 | 11.60 | 12.64 | 15.26 | 13.39 | 15.26 | 12.70 | 11.67 | 11.67 | 12.80 | 13.47 | 15.14 | 18.73 | 14.06 | 14.09 |
| s1 | 14.68 | 14.53 | 15.96 | 14.36 | 15.16 | 16.86 | 15.56 | 16.97 | 15.03 | 14.34 | 14.36 | 15.14 | 15.63 | 16.78 | 19.53 | 15.99 | 16.02 |
| s2 | 137.66 | 137.40 | 138.07 | 137.53 | 138.01 | 138.31 | 137.82 | 138.29 | 137.98 | 140.47 | 137.97 | 137.79 | 138.14 | 140.23 | 141.50 | 138.04 | 138.03 |

| k | inmem | s1 | s2 |
|---|---|---|---|
| 10 | 13.39 | 15.52 | 138.14 |
| 50 | 9.11 | 13.80 | 136.60 |
| 100 | 9.12 | 14.73 | 136.54 |

**Findings (checked for anomalies; none needs a code change).**
- **S2 is PCIe-bound as modelled:** 2n^2 B / S time rises to **24.9 GB/s**
  at large n, 95% of the measured `B_pcie = 26.25 GB/s` (19 GB/s at n=10k,
  where per-tile overheads matter). Independent of d (137–142 ms at n=40k
  for d = 2…3072) and of k.
- **In-memory reaches 474–546 GB/s** of 4n^2 B, 70–80% of
  `B_gpu = 679.35`; S1 is 15–25% slower than in-memory.
- **Capacity limits follow the 0.9 x budget arithmetic:** in-memory fits to
  n=76k (24 GB) / 107k (48 GB); S1 to 100k / 150k; S2 runs to 215k at both
  budgets. (S1 at n=107k, 24 GB is rejected although its triangle is only
  21.3 GiB of the 21.6 GiB usable: tiles and workspace come on top.)
- **In-memory / S1 time depends on the labels, not on d:** 11.5–18.7 ms
  across d at fixed n (K is precomputed, so d does not enter), and k=10 is
  *slower* than k=50/100 (13.4 vs 9.1 ms). The accumulation kernels
  (`accum_rows`/`accum_cols` in `src/tile_kernels.cu`) do shared-memory
  `atomicAdd` into a per-cluster accumulator; few or unbalanced clusters
  put more lanes of a warp on the same address, which serializes. The
  synthetic blobs give a different label balance for each d. Not a
  correctness issue; worth one sentence in the report, and a fair
  comparison point for S3, which has no atomics (sorted columns).

---

## 2026-12-05 — S3 v1/v2/v3 on the A6000 (gpu7) — *dev*

**Setup.** gpu7.cplab.cs.nycu.edu.tw, **GPU 6** (RTX A6000, 48 GB, 84 SMs,
6 MB L2), picked by `scripts/gpu7.sh` immediately before each sweep (GPU 9
was idle at first but was taken by another user before the sweeps started).
GPU 6 held another user's **idle 23,248 MiB allocation** throughout; foreign
utilization at the start of **every** run: **0%** (216/216, none contended).
Host load average (1 min) 16–497 at run start: 80 users, CPU heavily loaded
during the first sweep. Build: commit `e45ea0a` (clean), CUDA 12.4 on gpu7,
`make -j16` (sm_86). Reached from the PC through Windows `ssh.exe` as user
`yclai`. Specs `experiments/a6000_v3_*.json`; raw data on gpu7 in
`~/NYCU_PP-Final-Project/results/` and copied to `results/gpu7/` on the PC.
(2026-12-06: gpu7's `~/NYCU_PP-Final-Project` copy was removed; all of its
`results/` moved, checksum-verified, to `/home_nfs/yclai/NYCU_PP-Final-Project/results/`.)
n=40k unless stated, k=10, seed 1, `--budget-gb 24`, 10 iterations (A, C) or
30 (D), 3 reps (5 for D); same reduction as the 4070 Ti section.

**Correctness on the A6000.** `test_kkm`: 5177 checks, 0 failed (GPU 9).
`scripts/sanitize_s3.sh 3`: memcheck, racecheck, synccheck, initcheck x
k in {10, 300} x d in {20, 21} x P in {auto, 3}, n=2100: **32/32 runs, 0
errors, 0 hazards** (`results/gpu7/sanitizer_a6000/`).

**A. v1 / v2 / v3 vs d** (S ms; TFLOP/s = 2n^2 d / S; P = chosen split):

| d | v1 | v2 (P) | v3 (P, ws model) | v3 vs v2 | v2 TFLOP/s | v3 TFLOP/s |
|---|---|---|---|---|---|---|
| 16 | 4.771 | 3.014 (1) | 3.000 (1, 1.3 MiB) | −0.5% | 17.0 | 17.1 |
| 32 | 10.062 | 5.880 (1) | 5.567 (1, 2.6) | −5.3% | 17.4 | 18.4 |
| 50 | 19.781 | 10.937 (1) | 11.006 (1, 4.1) | +0.6% | 14.6 | 14.5 |
| 64 | 19.911 | 11.796 (1) | 11.383 (2, 2.7) | −3.5% | 17.4 | 18.0 |
| 96 | 30.486 | 18.582 (1) | 16.933 (2, 4.0) | −8.9% | 16.5 | 18.1 |
| 128 | 41.732 | 24.527 (1) | 22.373 (3, 3.7) | −8.8% | 16.7 | 18.3 |
| 192 | 64.069 | 37.854 (1) | 32.771 (5, 3.6) | −13.4% | 16.2 | 18.8 |
| 256 | 85.313 | 49.291 (1) | 44.855 (7, 3.9) | −9.0% | 16.6 | 18.3 |
| 384 | 129.749 | 83.837 (1) | 76.101 (13, 4.9) | −9.2% | 14.7 | 16.2 |
| 512 | 174.079 | 107.377 (1) | 103.724 (13, 6.5) | −3.4% | 15.3 | 15.8 |
| 1024 | 403.452 | 337.626 (1) | 319.878 (13, 13.0) | −5.3% | 9.7 | 10.2 |
| 2048 | 870.614 | 791.561 (1) | 767.206 (13, 25.9) | −3.1% | 8.3 | 8.5 |

Spread (min–max over 3 reps) is <= 1% for most points, up to 5% (v2 d=384).

**C. P sweep, v3** (S ms; model's choice in bold):

| d | P=1 | 2 | 4 | 7 | 13 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| 256 (ws fits from P=7) | 47.8 | 46.8 | 43.6 | **44.8** | 44.7 | 44.7 | 44.6 |
| 1024 (no P fits) | 340.6 | 324.2 | 256.8 (240–260) | 332.4 | **319.9** | 310.0 | 281.3 |

**D. Low d, v2 vs v3** (5 reps, 30 iterations):

| n | d | P (both) | v2 ms | v3 ms | v3 vs v2 | ranges overlap? |
|---|---|---|---|---|---|---|
| 10000 | 16 | 2 | 0.231 | 0.228 | −1.3% | yes |
| 10000 | 50 | 2 | 0.671 | 0.681 | **+1.5%** | no (0.671–0.673 vs 0.681–0.682) |
| 40000 | 16 | 1 | 3.133 | 3.110 | −0.7% | yes |
| 40000 | 50 | 1 | 10.797 | 10.849 | +0.5% | yes |
| 120000 | 16 | 1 | 28.178 | 27.995 | −0.6% | yes |
| 120000 | 50 | 1 | 98.060 | 98.530 | **+0.5%** | no (98.02–98.15 vs 98.46–98.71) |

**Findings.**
- **The predicted cliff near d ≈ 70 does not exist on the A6000.** v2 holds
  16–17 TFLOP/s from d=16 to d=256 although the model says its row tiles
  (168 slots x 128 x d x 4 B) exceed the 6 MB L2 from d ≈ 70; it eases to
  ~15 at d=384–512 and falls to 9.7 / 8.3 at d=1024 / 2048. The row-tile
  model explains the 4070 Ti, where the cliff sits exactly where the model
  puts it, but it is **not** a sufficient predictor across GPUs: an L2 miss
  on the row tile costs much less on the A6000 than on the 4070 Ti. Why
  cannot be measured here (no counters on gpu7). The proposal's `d < 57`
  region is therefore not threatened by an L2 cliff.
- **v3 helps on the A6000, but modestly:** 3–13% faster from d=64 to d=512
  (best at d=192), 3–5% at d=1024–2048. Throughput at d >= 1024 stays at
  ~10 TFLOP/s, so the A6000's high-d slowdown is **not** the row-tile effect
  that v3 removes; that is the case for the fallback (`cp.async` pipeline to
  keep more loads in flight), not for more block-order work.
- **C: the model's P is right where a P fits** (d=256: P=7 within 3% of the
  best, P=4), **and arbitrary where none fits** (d=1024: the model's P=13 at
  320 ms vs 257 ms at P=4, with no monotone trend in P; unexplained without
  counters).
- **D: v3 is slower at d=50 by 0.5–1.5%** at every n, clearly outside the
  (very tight) spread at n=10k and n=120k; faster by 0.6–1.3% at d=16. At P=1 (n >= 40k) v3's block
  mapping equals v2's, so the difference is code generation (v3: 128 regs,
  no stack; v2's float4 kernel: 128 regs + 8 B stack; v2 scalar: 127), not
  block order. n=10k d=50 (+1.5%, P=2) matches the 4070 Ti (+2.1%).
- **d=50 runs the slow scalar-load path** (d % 4 != 0): 0.219 ms per
  dimension vs 0.184 at d=32 and d=64 (+19%). Zero-padding X to d=52 is exact
  (it does not change any dot product) and would make Acoustic (d=50) take
  the float4 path: 4% more flops for ~19% less time per dimension, ≈ 13%
  faster. Not implemented.
- First A6000 S3 throughput (dev numbers; derived, not to be quoted): v2/v3
  sustain **15–18 TFLOP/s for d <= 512** at n=40k, k=10, below the assumed
  `F_eff = 19.35`. With `B_gpu = 679.35 GB/s`, 16.5 TFLOP/s would put the
  S3-vs-in-memory crossover at `2F/B ≈ 49` instead of 57. Replace `F_eff`
  only from the final sweeps, which also measure in-memory directly.

**Discarded.** A first launch of the three sweeps through a single
`gpu7.sh bash -c '...'` did nothing (the script's `printf %q` + heredoc
quoting broke the loop; `set -u` stopped it). The first rsync pull of the
results through Windows `ssh.exe` broke part-way (`write failed 11`) and
was redone as tar + base64; file counts match the remote.

---

## 2026-12-05 — S3 v3 (L2-aware block order) on the 4070 Ti — *dev*

**Setup.** Host "PC / WSL2, RTX 4070 Ti" (`DESKTOP-RTGAENL`, GPU 0, cc 8.9,
12 GB, 60 SMs, 48 MB L2, driver 621.35). Source = commit `2626dc4` for `src/`
and `tests/` (runs record `3e660e2-dirty`: the binary was built from the
identical tree before that commit; afterwards only docs and
`scripts/results_table.py` changed). Binary: CUDA **12.4.131**
(`.cuda/bin/nvcc`, `make -B ARCH="86 89"`); also built and tested with CUDA
13.2.78 (HPC SDK 26.5). k=10, seed 1, `--iters 10` (A, C) or `30` (D); S
time = median over iterations 2..N, then median over reps. `sweep.py
--settle-s 3`; runs starting at >= 10% utilization were rerun. Desktop load:
4–7% before most runs (one window at 7–14% around 22:35, see Discarded).
Specs `experiments/v3_*.json`; raw data `results/4070ti_v3_*/`, `ncu` reports
`results/4070ti_v3_ncu/`. **Timings are relative (same session, same card),
not report numbers.**

**Correctness.** `test_kkm` 5177 checks, 0 failed (both toolkits; also on the
A6000, see the gpu7 section). 30-iteration `--check`: n=40k d=50 and n=20k
d=600 (P from the L2 rule): label agreement 1.000000. S bitwise identical
across repeats for v3 with P in {auto, 3, 4}. v0–v2 SASS byte-identical before
and after the refactor. compute-sanitizer does not run under WSL (needs the
Windows debugger interface); run on gpu7 instead: 0 errors.

**A. Fix check, n=40k** (S ms, 3 reps; TFLOP/s = 2n^2 d / S):

| d | v1 | v2 (P) | v3 (P, ws model) | v3 / v2 speedup | v3 TFLOP/s |
|---|---|---|---|---|---|
| 128 | 35.9 | 20.7 (3) | 20.1 (3, 2.7 MiB) | 1.03 | 20.3 |
| 512 | 152.0 | 85.0 (3) | 80.0 (3, 10.8 MiB) | 1.06 | 20.5 |
| 1024 | 405.2 | 506.3 (3) | **163.8** (3, 21.5 MiB) | **3.09** | 20.0 |
| 2048 | 1045.6 | 1084.8 (3) | **334.5** (5, 29.0 MiB) | **3.24** | 19.6 |
| 3072 | 1620.2 | 1743.3 (3) | 998.1 (9, 33.5 MiB) | 1.75 | 9.9 |

`ncu` (n=40k, first launch; L2 hit / DRAM throughput / DRAM bytes / FMA pipe
/ top stall):

| | L2 hit | DRAM % | DRAM GB | FMA % | top stall |
|---|---|---|---|---|---|
| v2 d=512 | 98.2% | 2.5 | 0.9 | 58.9 | not_selected |
| v3 d=512 | 97.9% | 3.8 | 1.3 | 59.8 | not_selected |
| v2 d=1024 | 49.3% | 26.6 | 61.0 | 18.7 | long_scoreboard 8.7 |
| v3 d=1024 | **97.0%** | 4.6 | **3.3** | **60.9** | not_selected |
| v2 d=2048 | 42.2% | 24.9 | 114.4 | 17.7 | long_scoreboard 8.9 |
| v3 d=2048 | 75.0% | 18.8 | 28.5 | 54.8 | barrier 2.9, long_scoreboard 2.3 |

**C. P sweep, v3, n=40k, d=1024** (3 reps; auto picks P=3):

| P | 1 | 2 | 3 (auto) | 4 | 8 | 13 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| ws model (MiB) | 60.5 | 31.0 | 21.5 | 17.0 | 11.5 | 11.1 | 11.8 | 17.9 |
| S ms | 384.7 | 170.4 | 153.5 | 146.5 | 165.6 | 166.5 | 148.2 | 170.2 |
| TFLOP/s | 8.5 | 19.2 | 21.4 | 22.4 | 19.8 | 19.7 | 22.1 | 19.3 |
| L2 hit (`ncu`) | 55.2% | 97.3% | 96.4% | 93.8% | 89.8% | 85.1% | 86.5% | 84.5% |
| DRAM GB (`ncu`) | 45.1 | 3.5 | 3.7 | 7.9 | 12.9 | 15.4 | 15.4 | 17.0 |

Extra, d=3072 (not in the brief; to see whether P explains the partial fix):
P=9 (auto) 994.5 ms, 12: 1318.8, 16: 1251.6, 24: 1361.6, 32: 1108.6 ms. No P
does better than auto.

**D. Low d, v2 vs v3** (5 reps, 30 iterations; n=10k repeated with 15 reps):

| n | d | P (both) | v2 ms | v3 ms | v3 vs v2 |
|---|---|---|---|---|---|
| 10000 | 16 | 3 | 0.238 (15 reps) | 0.239 | +0.4% |
| 10000 | 50 | 3 | 0.630 (15 reps) | 0.643 | +2.1% (5 reps: +2.6%) |
| 40000 | 16 | 3 | 3.066 | 2.858 | −6.8% |
| 40000 | 50 | 3 | 9.734 | 9.834 | +1.0% |
| 120000 | 16 | 1 | 25.774 | 25.568 | −0.8% |
| 120000 | 50 | 1 | 87.850 | 88.267 | +0.5% |

Run-to-run spread (min–max over reps) is 5–10% at every point. At n=120k both
pick P=1, where v3's launch is v2's mapping exactly, so those rows measure
noise only. The one consistent sign is n=10k d=50: +2.1% / +2.6% in two
campaigns, inside the spread (v2 0.627–0.670, v3 0.631–0.681 ms).

**Findings.**
- **Hypothesis confirmed** on this card. At d=1024 v3 brings the L2 hit rate
  back from 49% to 97%, DRAM bytes from 61 GB to 3.3 GB, FMA pipe use from
  19% to 61%, and the stall mix back to `not_selected` (issue-bound); S time
  3.1x faster, at the same ~20 TFLOP/s as d <= 512. Same at d=2048 (3.2x),
  with L2 75%.
- **The model predicts the regime correctly.** C: P=1 (60.5 MiB > 33.6 MiB
  target) is the only slow point (2.6x); every P whose working set fits is
  within 16% of the best, inside a 5–10% run-to-run spread. The optimum is
  flat, not sharp at sqrt(slots) ≈ 11.
  The auto choice (smallest P that fits) is within noise of the best
  (P=4, 146.5 ms) and moves the fewest DRAM bytes after P=2.
- **Larger P costs DRAM traffic** (3.5 GB at P=2 → 17 GB at P=32): every
  extra wave re-streams the column data. Harmless here (DRAM <= 23% busy),
  but a reason to keep "smallest P that fits", not "largest P".
- **Byte model, for the roofline bridge.** No fit: "row tile re-read from
  DRAM per column tile" = 313 x 313 x 0.5 MB ≈ 49 GB, measured 45 GB (v3 P=1)
  and 57–61 GB (v2), within ~25%. Fit: "row tiles once + one column sweep per
  wave" gives 1.0–3.6 GB for P=2–8 vs 3.3–12.9 GB measured: right trend, a
  lower bound, 1.2–3.5x low.
- **d=3072 is the model's limit on this card.** The smallest possible working
  set, at P ≈ sqrt(120) ≈ 11, is (10.9 + 11) x 1.5 MiB ≈ 33 MiB, which is
  already the 70% target, so no P keeps the row tiles in L2, and the sweep
  confirms it (auto P=9 is best; 9.9 TFLOP/s). This is the regime the A6000
  reaches at d ≈ 330 (168 slots, 6 MB L2). Beyond it the remaining fix is
  hiding DRAM latency (the `cp.async` pipeline, not implemented), not block
  order.
- **D: no regression beyond noise**; v3 and v2 run the same number of blocks
  with the same P at every low-d point and differ only in launch order.
- v2's float4 kernel `s3_big_kernel<true>` uses 128 registers plus an 8-byte
  stack frame under CUDA 12.4 (127/0 under 13.2); v3's kernels are 128/0 under
  both.

**Discarded.** (1) A first pass of D at n=10k (15 reps) and the d=3072 P sweep
ran while the desktop load was 7–14% (most runs flagged contended, and the
d=3072 survivors were 14–21% slower than the reruns); both were rerun with
`--force` once the card was back at 4%. (2) A first `ncu` pass was stopped
part-way to free the card for timings; its orphaned profiled process held
the GPU at 100% until killed by PID. No timing ran during that window (the
reruns started after the card read 4% again); the two reports finished
before the stop were kept, the partial one deleted. (3) A first local
compute-sanitizer pass reported "2 errors" per run: these were the WDDM
debugger-interface failure, not kernel errors (`results/v3_sanitizer/`).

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

- S3 high-d slowdown: row-tile L2 thrashing confirmed and fixed by v3 on the
  4070 Ti (3.1–3.2x at d=1024–2048). On the A6000 the predicted d ≈ 70 cliff
  does not exist and v3 gains only 3–13%; its d >= 1024 slowdown (~10
  TFLOP/s) has another cause. Candidate: `cp.async` multi-stage pipeline
  (needs approval). Re-check the 4090's d=512 / n >= 112k cliff with v3 on a
  cplab 4090.
- S3 default: **v3 since 2026-12-06** (padding check on the A6000, no
  regression anywhere; uncommitted until reviewed). Padding X to a multiple
  of 4 is implemented in v3 (d=50: −6.6 to −10.1%).
- Profiling counters are unavailable on gpu3 **and gpu7**; counter-based
  profiling only on the 4070 Ti PC. A6000 roofline: **done** (measured roofs,
  byte model in `scripts/roofline.py`, `plots/roofline.pdf`).
- ~~nsys does not run on gpu7~~: the installed 2022.1.3 fails, nsys 2025.6.3
  from NVIDIA's redist works (2026-12-07, S2 overlap section).
- From 2026-12-08's reviews: figure labels and refresh done (item C). The
  OpenMP comparison is not rerun: gpu7 is shared and will not be quiet; the
  report states the load (41–51). `analyze_*.py` are archived in
  `experiments/archive/campaign_20261208/`.
- Popcorn baseline: **run on gpu7 2026-12-07** (datasets, datasets_24g,
  vs_n, vs_d, vs_k; see that section). Run it with `LD_LIBRARY_PATH` unset,
  or it loads CUDA 12.4's cuSPARSE and crashes (`sweep.py` does this). Popcorn's
  objective for n > 65,536 is wrong (uint32 overflow reading K's diagonal; only
  the printed objective, see "Popcorn objective: 32-bit index overflow");
  Popcorn needs 2x K at d >= 512.
- ~~S2 (周廷威): check the total pinned size against `HostBudget` before
  allocating.~~ Done 2026-12-07: over-budget S2 now fails before pinning.
- ~~S2 copy/compute overlap fraction~~ Done 2026-12-07: 99.5% of kernel
  time hidden on the A6000 (nsys 2025.6 works on gpu7); see that section.
- Update `hardware.md` Section 4 and `main.tex` Section 6 with the measured
  `F_eff` (15.9–16.6 TFLOP/s at d=50) and crossovers (≈ 68 / ≈ 600) once the
  2026-12-06 sections are signed off.
- `kkm --check` on Acoustic aborts with an uncaught BudgetError (the CPU
  reference K needs 23 GiB, more than the host budget); should exit cleanly.
- Confirm the S2/S3 crossover on the 4090 more finely (d = 640, 768, 896 at
  n=80k); bracketed between 512 and 1024 so far.
- Optional: BK=4 path for d <= 4; pack small clusters into shared tiles for
  k >> 100.
- All A6000 measurements on gpu7 for the report: **done 2026-12-06**
  (vs_n, vs_d, vs_k, datasets, cpu_threads; S3 = default v3), pending
  sign-off. Popcorn / FlashKKM, new Letter, CIFAR-10, CPU on datasets:
  **done 2026-12-07** (that section).
