# Experiments: how to run them and what you can change

Everything needed to produce the measurements and figures for the report.
Three scripts, each with one job, so experiments run once (on gpu7) and the
tables and figures can be rebuilt anywhere, as often as needed:

```
experiments/<name>.json      what to run (a "spec")
   │  scripts/sweep.py       runs bin/kkm once per configuration and repetition
   ▼
results/<name>/<run>.json    one report per run (+ <run>.log, kkm's output)
   │  scripts/collect.py     flattens the reports into a table
   ▼
results/<name>/runs.csv      one row per run
   │  scripts/plot.py        median over repetitions, one line per strategy
   ▼
plots/<figure>.pdf           figure for the report
```

`results/`, `plots/` and `*.csv` are git-ignored. The summaries the report uses
(`runs.csv`, batch logs, profiler exports) are committed in
`experiments/archive/`, see its README.

## Quick start

On gpu7 (through `scripts/gpu7.sh`, which syncs, builds, and picks the
idlest GPU right before the run):

```bash
python3 scripts/sweep.py experiments/vs_n.json --dry-run          # check the run list first
scripts/gpu7.sh python3 scripts/sweep.py experiments/vs_n.json    # run it
```

Afterwards, anywhere with Python 3 and matplotlib (copy `results/` over first):

```bash
python3 scripts/collect.py results/vs_n
python3 scripts/plot.py results/vs_n/runs.csv --x n --filter p_budget_gb=24 \
    --logx --logy -o plots/vs_n_24g.pdf
```

Long batches (several specs, an hour or more): run them detached on gpu7 with
`scripts/run_sweeps.sh`. It picks one GPU that is below 10% utilization and
has `MIN_FREE_GIB` (default 46) free, which the in-memory path at the 48 GB
budget needs; holds a 256 MiB placeholder there (`tools/gpu_hold.cu`, no
compute) so `nvidia-smi` shows the card in use between the short runs; and
releases it when the batch ends. The placeholder also exits by itself if the
batch dies, and after 8 hours at most.

```bash
scripts/gpu7.sh                                   # sync + build only
ssh gpu7 'cd NYCU_PP-Final-Project && SWEEP_ARGS="--only strategy=inmem,s1,s2" \
  setsid nohup scripts/run_sweeps.sh experiments/vs_k.json experiments/vs_d.json \
  > results/batch.log 2>&1 < /dev/null &'
```

On a laptop, to check that the pipeline works (small sizes, numbers are
**not** for the report):

```bash
python3 scripts/sweep.py experiments/smoke.json
python3 scripts/collect.py results/smoke
python3 scripts/plot.py results/smoke/runs.csv --x n --logx --logy -o plots/smoke.png
```

## The specs in this directory

| Spec | Measures | Runs | Where |
|---|---|---|---|
| `vs_n.json` | ms/iter vs n at d=50, k=10, for 24 and 48 GB budgets; n spans the in-memory limits (76k, 107k), the S1 limit (152k) and the worked example (215k) | 216 | gpu7 |
| `vs_d.json` | ms/iter vs d at n=40000, k=10; d covers Letter (16), Acoustic (50), the predicted crossovers (57, 737) and CIFAR-10 (3072) | 153 | gpu7 |
| `vs_k.json` | k = 10, 50, 100 at n=40000, d=50 | 27 | gpu7 |
| `datasets.json` | the four real datasets x k = 10, 50, 100 at 48 GB, our strategies and Popcorn (needs `scripts/fetch_datasets.sh`, S3 and the Popcorn build first) | 216 | gpu7 |
| `datasets_24g.json` | in-memory, S1 and Popcorn on the real datasets at 24 GB: which ones fit | 12 | gpu7 |
| `vs_n_popcorn.json` | Popcorn and FlashKKM on the `vs_n` grid; writes into `results/vs_n` next to our strategies | 144 | gpu7 |
| `vs_d_popcorn.json` | Popcorn, FlashKKM TF32 and FP16 on the `vs_d` grid, into `results/vs_d` (FlashKKM vs S3 across d) | 153 | gpu7 |
| `cpu_threads.json` | OpenMP scaling, 1..64 threads, n=20000 | 21 | gpu7 (64 cores) |
| `xover_inmem.json` | S3 vs in-memory crossover: d = 64..100 step 4, k = 10 and 50, n=40k, 48 GB | 120 | gpu7 |
| `xover_k50.json` | S3 vs in-memory crossover at k=50 (where in-memory's atomics stop colliding): d = 16..60, n=40k, 48 GB | 60 | gpu7 |
| `xover_s2.json` | S3 vs S2 crossover: d = 512..737, n=40k, k=10, 48 GB | 48 | gpu7 |
| `large_n.json` | beyond in-memory and S1: S3 at n = 300k, 500k, 1M and S2 at 300k (S2 at 500k/1M exceeds the host budget: over_budget), d=50, k=10 | 18 | gpu7 |
| `s2_overlap.json` | S2 copy/compute overlap: full pipeline vs H2D copies only vs kernels only (`s2_mode` 0/1/2), nbuf = 1 and 3, n = 40k and 100k, d=50, k=10, 24 GB. Timing only; the overlap itself comes from an nsys timeline (`scripts/s2_timeline.py`), because concurrent kernels also slow the copies | 36 | gpu7 |
| `popcorn10_vs_d.json`, `popcorn10_vs_n.json`, `popcorn10_datasets.json`, `popcorn10_datasets_s3.json` | Popcorn vs in-memory / S3 with 10 reps (Popcorn has a ~10% slow mode; quote medians): vs_d at n=40k, d=32..100; vs_n at d=50, n=40k..107k; the datasets | 300 / 180 / 240 / 60 | gpu7 |
| `a6000_v0.json`, `a6000_v0_k1000.json` | S3 v0..v3 at n=40k, d = 4/16/50/256 (k=10) and d=50, k=1000 (report Table 1) | 48 / 12 | gpu7 |
| `cpu_threads_default.json`, `cpu_threads_close.json`, `cpu_threads_interleave.json` | OpenMP scaling n=20k, 1..64 threads, 3 reps; the same spec run three ways: plain; with `OMP_PROC_BIND=close OMP_PLACES=cores` in the environment; with `--kkm scripts/kkm_interleave.sh` (`numactl --interleave=all`) | 33 each | gpu7 |
| `skew_frozen.json`, `skew_frozen_s3v0.json` | S time vs Zipf-skewed cluster sizes (`init_skew` 0..3), labels frozen (`freeze_labels`), sizes recorded; n=40k, d=50, k = 10, 100 | 144 / 36 | gpu7 |
| `skew_free.json` | the same starts, labels updated normally: how fast the skew dissolves (`cluster_sizes` per iteration) | 72 | gpu7 |
| `popcorn10_vs_d26.json`, `popcorn10_vs_d_k50.json` | Popcorn with 10 reps at d=26 (k=10), and over the d grid at k=50; n=40k | 10 / 170 | gpu7 |
| `vs_d_k50.json` | the d sweep at k=50, n=40k, 48 GB | 306 | gpu7 |
| `flash2_vs_d.json`, `flash2_datasets.json` | FlashKKM TF32 / FP16 at large d and on MNIST, CIFAR-10; run with `POPCORN_FLASH_STAGES=2` | 36 / 36 | gpu7 |
| `s3_split_a6000.json` | S3 split factor P by n and d, k=10 | 180 | gpu7 |
| `datasets_cpu.json`, `datasets_cpu_k50.json` | OpenMP version on the four datasets, 64 threads, k=10 and k=50 / 100 | 12 / 24 | gpu7 (64 cores) |
| `smoke.json` | pipeline check; 0.25 GB budget so in-memory goes over budget at n=8000 | 24 | laptop |
| `cpu_threads_local.json` | OpenMP scaling on a laptop, n=8000 | 10 | laptop |

The n list, d list and repetition counts are first choices; edit them freely.
The GPU specs include `"s3"` in their `strategy` lists.

## Writing or editing a spec

```json
{
  "name": "vs_n",
  "reps": 3,
  "timeout_s": 3600,
  "base": {"d": 50, "k": 10},
  "grid": {"budget_gb": [24, 48], "strategy": ["inmem", "s1", "s2"], "n": [10000, 20000]}
}
```

| Key | Meaning |
|---|---|
| `name` | output directory, `results/<name>/`. Use a new name for a new experiment. |
| `reps` | how many times each configuration runs (default 1). Use ≥ 3 for the report. |
| `timeout_s` | optional; a run longer than this is killed and recorded as `timeout`. |
| `base` | parameters every run shares. |
| `grid` | parameters that vary; every combination runs (Cartesian product). 2 × 3 × 2 above = 12 configurations, × `reps`. |

A parameter may sit in `base` or in `grid`, not both. The run name is built
from the `grid` parameters (`budget_gb-24_strategy-s2_n-20000_rep0`), so
moving a parameter between `base` and `grid` changes run names.

### Parameters (all map to `bin/kkm` flags)

| Parameter | kkm flag | Meaning | kkm default |
|---|---|---|---|
| `strategy` | `--strategy` | `cpu`, `inmem`, `s1`, `s2`, `s3` | `s2` |
| `n`, `d` | `--synthetic N D` | synthetic Gaussian blobs, n points in d dims (give both) | — |
| `input` | `--input` | a KKM1 binary dataset instead of `n`/`d` | — |
| `libsvm` | `--libsvm` | a libSVM text dataset instead of `n`/`d` (slow to parse; prefer `input`) | — |
| `k` | `--k` | clusters, 1..1024 | 10 |
| `iters` | `--iters` | iterations; keep 30 (matches Popcorn) | 30 |
| `seed` | `--seed` | data and initial-label seed; keep fixed so reps see identical input | 1 |
| `centers` | `--centers` | blob centers in the synthetic data | = k |
| `budget_gb` | `--budget-gb` | nominal GPU budget; 90% is usable (10% headroom) | 24 |
| `host_budget_gb` | `--host-budget-gb` | pinned host budget for S2, and the CPU path's K | 0.8 × MemAvailable |
| `tile` | `--tile` | tile edge for S1/S2 | 4096 |
| `nbuf` | `--nbuf` | S2 device buffers = CUDA streams | 3 |
| `s2_mode` | `--s2-mode` | S2 timing ablation for the overlap measurement: 0 full, 1 H2D copies only, 2 kernels only (1 and 2 give a wrong S; timing only) | 0 |
| `s3_variant` | `--s3-variant` | S3 version: 0 atomic (the proposal's design), 1 cluster-sorted columns, 2 sorted + 128x128 core, 3 = 2 with L2-aware block order (P pieces of a row block run together; P from the L2 size) and X zero-padded to a multiple of 4 columns when d % 4 != 0 (exact; float4 loads) | 3 |
| `s3_split` | `--s3-split` | S3 v2/v3: column pieces per row block (0 = auto: v2 from the SM count, v3 also from the L2 size; max 64) | 0 |
| `init_skew` | `--init-skew` | initial labels from Zipf(s) over the k clusters (cluster j has weight (j+1)^-s); 0 = uniform, bit-identical to the old labels | 0 |
| `record_sizes` | `--record-sizes` | 1: report `cluster_sizes` (sizes entering each iteration) and `final_sizes` | 0 |
| `freeze_labels` | `--freeze-labels` | 1 (GPU strategies only): keep the initial labels every iteration, to time S at a fixed size distribution | 0 |
| `threads` | `--threads` | OpenMP threads for `cpu` | all cores |

Turn a real dataset into a KKM1 file once, then sweep it with `input`:
`./bin/kkm --libsvm acoustic.txt --save-data data/acoustic.kkm1`
(`data/` is git-ignored). For the four evaluation datasets
`scripts/fetch_datasets.sh` does this; see "Real datasets" below.

## `scripts/sweep.py` options

| Option | Effect |
|---|---|
| `--dry-run` | print every kkm command and the run count; run nothing |
| (none) | run; finished runs (`ok` / `over_budget`) are **skipped**, so rerunning resumes an interrupted sweep |
| `--rerun-contended` | also redo finished runs that were flagged `contended` |
| `--force` | redo everything |
| `--kkm PATH` | binary to use (default `bin/kkm`) |
| `--out DIR` | parent of `<name>/` (default `results/`) |
| `--busy-pct P` | GPU utilization before a run at which it is flagged contended (default 10) |
| `--settle-s S` | pause before measuring the GPU load, so our previous run has left the sample (default 2) |
| `--only KEY=V1,V2` | run only configurations whose KEY takes one of the values (repeatable). Run ids are unchanged, so e.g. `--only strategy=inmem,s1,s2` now and the full spec later fills in only the missing runs |

Behaviour worth knowing:

- **`over_budget` is a result, not a failure.** kkm exits 3 when a strategy
  cannot fit the budget; that is exactly where the vs_n plot draws its
  "over budget" line. The sweep exits non-zero only for `timeout`, `crash`
  or `error` runs.
- **Repetitions are interleaved**: every configuration once, then all of them
  again. Load on the shared machine drifts; this keeps a busy period from
  landing on all repetitions of one configuration.
- **Contention is recorded for every run**: GPU utilization and memory
  right before and after, host load before, and the git commit. A GPU run
  that starts with utilization ≥ `--busy-pct` is flagged `contended`;
  `plot.py` leaves those out. Rerun them with `--rerun-contended` once the
  GPU is idle. CPU runs are never flagged on GPU load.
- One run at a time on one GPU, so the course's one-GPU rule holds.

### Run status values

| Status | Meaning |
|---|---|
| `ok` | finished |
| `over_budget` | the strategy does not fit the GPU or host budget at this size (expected) |
| `timeout` | exceeded `timeout_s` |
| `error` | kkm reported an error (message in the report's `error` field) |
| `crash` | kkm died without a report (CUDA error, signal); see `<run>.log` |

For the Popcorn strategies, `over_budget` means an allocation failed under
the budget during the run (Popcorn has no budget of its own), and `error`
is expected for FlashKKM at large d unless `POPCORN_FLASH_STAGES=2` is set. See `baselines/popcorn/README.md`.

## `scripts/collect.py` output: `runs.csv`

```bash
python3 scripts/collect.py results/vs_n                              # -> results/vs_n/runs.csv
python3 scripts/collect.py results/vs_d results/vs_k -o all.csv      # several sweeps into one table
```

| Column | Meaning |
|---|---|
| `p_<param>` | the parameters of the run, as given in the spec |
| `status`, `contended` | see above |
| `iter_ms_med`, `iter_ms_min` | time per iteration (S + assignment), median / min over iterations **2..N** |
| `iter_ms_first` | iteration 1 on its own (it carries warm-up cost) |
| `iter_ms_mean` | mean over **all** iterations, iteration 1 included. The only per-iteration time the Popcorn baseline has (its run time / iterations), so compare Popcorn on this column; it is empty in `iter_ms_med` and `s_ms_*` for Popcorn |
| `s_ms_med`, `s_ms_min` | time of `compute_S` alone (CUDA events), iterations 2..N |
| `setup_ms` | one-time construction (building K or the tiles; CPU: building K) |
| `upload_ms`, `total_ms` | upload of X; end-to-end time inside kkm |
| `device_peak`, `host_peak` | peak device / pinned host bytes actually allocated |
| `device_limit`, `host_limit`, `budget_bytes` | the limits in force |
| `objective_last` | final objective; equal across strategies up to rounding |
| `gpu_util_before`, `gpu_util_after`, `gpu_mem_used_before_mib`, `host_load_before` | load around the run |
| `wall_s`, `exit_code`, `git`, `started_utc` | bookkeeping |

## `scripts/plot.py`

| Option | Effect |
|---|---|
| `--x COL` | x axis: `n`, `d`, `k`, `threads`, … (required) |
| `--y COL` | y axis (default `iter_ms_med`; also `s_ms_med`, `setup_ms`, `total_ms`, `device_peak`) |
| `--series COL` | one line per value (default `strategy`) |
| `--filter COL=VALUE` | keep matching rows; repeatable. Numeric compare, so `p_budget_gb=24` matches `24.0` |
| `--logx`, `--logy` | log axes, plain numbers (ticks at 1-2-5; powers of ten on an x axis wider than 100x) |
| `--model MACHINE` | overlay the cost model's predicted S time as dashed lines (see below); use with `--y s_ms_med` |
| `--speedup` | plot time(smallest x) / time, with an ideal line (for thread scaling) |
| `--keep-contended` | include contended runs |
| `--title`, `--xlabel`, `--ylabel` | override labels |
| `-o FILE` | output; `.pdf` for the report (vector), `.png` to look at |

Each point is the median over repetitions; the error bar spans min..max. A
dotted vertical line marks the first x at which a strategy went over budget.
A point must come from one configuration: if another sweep parameter varies
at the same x (e.g. `vs_n` has two budgets), `plot.py` stops and names the
`--filter` to add, rather than silently mixing them.
Each strategy keeps one color in every figure (in-memory blue, S1 orange,
S2 green, S3 yellow, CPU pink).

The report figures:

```bash
python3 scripts/plot.py results/vs_n/runs.csv --x n --filter p_budget_gb=24 --logx --logy -o plots/vs_n_24g.pdf
python3 scripts/plot.py results/vs_n/runs.csv --x n --filter p_budget_gb=48 --logx --logy -o plots/vs_n_48g.pdf
python3 scripts/plot.py results/vs_d/runs.csv --x d --logx --logy -o plots/vs_d.pdf
python3 scripts/plot.py results/vs_k/runs.csv --x k -o plots/vs_k.pdf
python3 scripts/plot.py results/cpu_threads/runs.csv --x threads --speedup --logx --logy -o plots/cpu_scaling.pdf
```

## Real datasets

The proposal evaluates on the libSVM datasets Popcorn uses (Sec. 6.4).
`scripts/fetch_datasets.sh` downloads them into `data/raw/`, checks their
SHA-256 against `scripts/datasets.sha256`, and converts them with `kkm` to
`data/<name>.kkm1` (no GPU needed; `bin/kkm` must be built):

```bash
scripts/fetch_datasets.sh                  # all four
scripts/fetch_datasets.sh acoustic letter  # some
python3 scripts/sweep.py experiments/datasets.json --dry-run
```

| Name | libSVM file | n | d | classes | full K (`4n^2`) |
|---|---|---:|---:|---:|---:|
| `acoustic` | `vehicle/acoustic_scale.bz2` | 78,823 | 50 | 3 | 23.15 GiB: **over the 24 GB budget** |
| `letter` | `letter.scale.tr` | 10,500 | 16 | 26 | 0.41 GiB |
| `mnist` | `mnist.scale.bz2` | 60,000 | 780 | 10 | 13.41 GiB |
| `cifar10` | `cifar10.bz2`, values / 255 | 50,000 | 3,072 | 10 | 9.31 GiB |

Choices, and why:

- **Training sets only**, so n matches Popcorn's Table 2 (78,823 / 10,500 /
  60,000 / 50,000).
- **Letter is `letter.scale.tr`**: its n = 10,500 is the n Popcorn reports.
  It has **16 features**; Popcorn's table prints d = 26, the number of
  classes. Both are below the d ≈ 57 crossover, so the argument holds, but
  quote d = 16.
- **Scaled versions** where libSVM has them (Acoustic to [-1, 1], MNIST and
  Letter to [0, 1]), and CIFAR-10's 0..255 pixels divided by 255 here (the
  `mnist.scale` convention). With raw pixels the degree-2 kernel reaches
  ~4 x 10^16, and summing such values into S in fp32 risks losing the small
  differences the assignment compares; scaling avoids the question (not
  measured). Popcorn's paper does not say which version it used. Timings do not depend
  on the values, only on n, d and k.
- k = 10, 50, 100 for every dataset, as in Popcorn; 30 iterations.

Checksums of all four files are recorded in `scripts/datasets.sha256`. If the site
is down, the script falls back to web.archive.org; `LIBSVM_BASE` points it at
any other mirror.

`datasets.json` runs in-memory, S1, S2, S3, Popcorn and FlashKKM at 48 GB
(everything fits there; FlashKKM runs MNIST and CIFAR-10 only with
`POPCORN_FLASH_STAGES=2`, which `flash2_datasets.json` needs); `datasets_24g.json` runs only in-memory, S1 and Popcorn at 24 GB,
the strategies whose fit depends on the GPU budget, to show which datasets
Popcorn cannot run on a 24 GB card (predicted: Acoustic). The
`input` paths are relative, so run the sweep from the repository root, as
`scripts/gpu7.sh` does. `costmodel.py validate` and `select` work on these
results as on synthetic ones (n and d come from each run's report).

## `scripts/costmodel.py`: cost model and selector

The proposal's cost model (Sec. 6) as code, checked against `runs.csv`.
Predicted time to compute `S` once:

| Strategy | Term | Rate |
|---|---|---|
| `inmem` | read `4n^2` bytes of K | `B_gpu` |
| `s1` | read the upper tiles twice (rows pass + mirrored columns pass) = exactly `4n^2` bytes; our addition, the proposal has no S1 term | `B_gpu` |
| `s2` | move the upper tiles over PCIe, `~2n^2` bytes (exactly `2n^2 + 2nT` for tile edge `T`) | `B_pcie` |
| `s3` | `2n^2 d` flops of `X X^T` | `F_eff(d)` |
| `popcorn` | read `4n^2` bytes of K, like `inmem`; memory `4n^2`, or `2 x 4n^2` when n/d <= 100 (Popcorn's SYRK path), + 32 MiB | `B_popcorn` (optional `B_popcorn_GBps` in a profile; timed on `iter_ms_mean`, `--popcorn-metric`) |

`--leading` gives the proposal's leading-order terms (Eq. 6, Table 1); without
it the byte counts are exact for our tiling. Like the proposal, the model
leaves out the kernel function, the accumulation into S, synchronization,
reading X, assignment and construction, so it is a lower bound and the
interesting output is the **measured / predicted ratio**.

Memory per strategy is the sum of the allocations in `src/` and matches a
run's `device_peak` byte for byte (checked on every strategy, including all
four S3 variants). The one exception is the S3 v2/v3 split buffer
(`P x n x k` floats), which is modeled only when `s3_split` is forced in
the spec, because the automatic `P` depends on the GPU. A strategy fits when
it is within `0.9 x` budget and its pinned memory within the host budget,
exactly as `budget.cu` decides.

**Machine profiles** are in `experiments/machines.json`. `a6000` holds the
proposal's constants: `B_gpu` and `B_pcie` measured, **`F_eff` assumed** (half
of peak). `F_eff` may be a number or a table `[[d, TFLOP/s], ...]`
(interpolated in log d, clamped outside the table), because S3's throughput
depends on d (see `RESULTS.md`).

| Command | What it does |
|---|---|
| `limits [--machine M] [--d 50 --k 100]` | max n per strategy at 24/48 GB (Table 1) and the crossover d values |
| `predict --n N --d D [--k K --budget-gb G --leading]` | memory, fit and predicted time of each strategy, and the selector's choice |
| `calibrate runs.csv --name NAME [--filter ...] [--base M] -o FILE` | effective `B_gpu` (from inmem), `B_pcie` (from s2), `F_eff` per d (from s3) implied by measured runs; writes a profile |
| `validate runs.csv [--machine M] [-o out.csv]` | per configuration: measured vs predicted time, model memory vs `device_peak`, predicted fit vs actual status |
| `select runs.csv [more.csv ...] [--machine M] [--metric iter_ms_med] [--exclude COL=VALUE] [--no-popcorn]` | pools the CSVs; Popcorn is a candidate when the profile has `B_popcorn` and the metric has Popcorn times (`--metric iter_ms_mean`). Selector accuracy (how often it picks the measured fastest), regret (how much slower its pick was), and how often each fixed choice would have been best |

`--machine` takes a profile name in `machines.json` or `path.json[:name]`.
All `runs.csv` commands take `--filter COL=VALUE` and `--metric COL`
(default `s_ms_med`, the quantity the model predicts; `select` defaults to
`iter_ms_med`, the time a user cares about). Contended runs are dropped.

Workflow once gpu7 results exist:

```bash
# 1. the proposal's numbers (Table 1, crossovers 57 / 737, Sec. 6.3 example)
python3 scripts/costmodel.py limits
python3 scripts/costmodel.py predict --n 215373 --d 50 --k 100 --budget-gb 48 --leading
# 2. replace the assumed F_eff: calibrate on ONE sweep ...
python3 scripts/costmodel.py calibrate results/vs_d/runs.csv --name a6000_measured \
    --base a6000 -o experiments/a6000_measured.json
# 3. ... and validate / select on ANOTHER (held out), so the fit is not checked on itself
python3 scripts/costmodel.py validate results/vs_n/runs.csv --machine experiments/a6000_measured.json
python3 scripts/costmodel.py select results/vs_n/runs.csv --machine experiments/a6000_measured.json
# 4. figures with the prediction overlaid
python3 scripts/plot.py results/vs_d/runs.csv --x d --y s_ms_med --logx --logy \
    --model experiments/a6000_measured.json -o plots/vs_d_model.pdf
```

Run both the a-priori profile (`a6000`, what the proposal predicted) and the
calibrated one: the first tests the proposal, the second tests the model's
form (time `~ n^2`, flat in d for inmem/s2). Once `F_eff` is measured on
gpu7, update `proposal/hardware.md` Section 4 as `CLAUDE.md` requires. A
profile calibrated on another GPU (a laptop, gpu3's 4090) describes that GPU
only.

Self-test, no GPU needed (reproduces the `hardware.md` numbers):
`python3 scripts/test_costmodel.py`.


## Popcorn baseline

Popcorn itself (not our `inmem`) runs as the strategies `popcorn`,
`popcorn_flash` (FlashKKM, TF32) and `popcorn_flash_fp16` through its own
driver, `.popcorn/bin/popcorn_bench`, which `sweep.py` calls instead of
`bin/kkm` (`--popcorn PATH` overrides it). Build it once per machine:

```bash
scripts/gpu7.sh baselines/popcorn/build.sh --fetch-cuda    # CUDA 12.9: Popcorn breaks on 12.4
scripts/gpu7.sh python3 scripts/sweep.py experiments/vs_n_popcorn.json
python3 scripts/collect.py results/vs_n
python3 scripts/plot.py results/vs_n/runs.csv --x n --y iter_ms_mean     --filter p_budget_gb=24 --logx --logy -o plots/vs_n_popcorn_24g.pdf
```

Read `baselines/popcorn/README.md` before using the numbers. The points that
matter for any figure:
- Popcorn reports no per-iteration times: compare it on `iter_ms_mean`.
- Its budget is imposed by a ballast allocation: it runs until an allocation
  fails, and its limit includes the cuBLAS / cuSPARSE workspaces.
- FlashKKM needs `POPCORN_FLASH_STAGES=2` in the environment for d >= 384 (TF32)
  or 768 (FP16) on sm_86 / sm_89; without it the launch fails.
- Requirements: CUDA 12.9, network access, cmake >= 3.24, GCC <= 14, about 6 GB.

## Requirements

- `sweep.py`, `collect.py`, `costmodel.py`: Python 3.8+, standard library only (runs on gpu7 as-is).
- `plot.py`: matplotlib.
- `bin/kkm` built for the GPU you run on (`make` on gpu7; see `CLAUDE.md`).
- Popcorn strategies: `.popcorn/bin/popcorn_bench` from `baselines/popcorn/build.sh`
  (its own requirements are in `baselines/popcorn/README.md`).
