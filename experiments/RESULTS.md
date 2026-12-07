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

- In the full pipeline the copies are back to back: gaps total 0.14 ms per
  iteration, median 2.6 µs.
- Each copy runs at 25.0–26.6 GB/s (median 25.5) when kernels run next to
  it, against 27.0 GB/s with no kernels.
- The cause of the slowdown (device-memory or interconnect contention from
  the kernels) is not established; we have no counters for it.
- Figure: `plots/s2_timeline_a6000_nbuf3.png`.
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
- Popcorn baseline: not in the repo yet (張程翔); run as one more
  `run_sweeps.sh` step on gpu7 when it lands.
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
  sign-off; Popcorn still to add.
