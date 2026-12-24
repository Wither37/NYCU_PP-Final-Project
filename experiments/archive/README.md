# Archived result summaries

Summaries of the results behind the final report and every campaign that
`experiments/RESULTS.md` marks *final* or *final candidate*: one `runs.csv`
per sweep, the batch scripts and logs, and the profiler CSV exports. They are
taken from `results/` on the cplab NFS clone and the 4070 Ti PC on
2026-12-08.

The full detail stays out of git, in `results/` (git-ignored) on the NFS clone
`/home_nfs/yclai/NYCU_PP-Final-Project` and on the report author's machine:
- one JSON report per run (`kkm --json`, with the `meta` object from
  `scripts/sweep.py`);
- per-run logs and `cluster_sizes` histograms;
- the sanitizer logs;
- the binary `.ncu-rep` / `.nsys-rep` files.

**Path rule:** `results/<name>` in RESULTS.md is `experiments/archive/<name>`
here. That entry gives the host, GPU index, build (commit + `git diff HEAD |
sha1sum`), foreign load and any discarded runs for each campaign.

Each `runs.csv` (`scripts/collect.py`) has one row per run: parameters,
status, times, peak memory, budgets, objective, the git build, and the GPU
utilization and host load before the run. Its `started_utc` column is UTC;
RESULTS.md uses +08.

| directory | host / GPU | used for |
|---|---|---|
| `vs_n`, `vs_d`, `vs_k`, `large_n` | gpu7, A6000 | Fig. 4, Tables 2-3, cost-model calibration (`vs_d`, n = 40k) and validation (`vs_n`) |
| `xover_inmem`, `xover_k50`, `xover_s2` | gpu7, A6000 | Table 4 crossovers, selector (n = 40k set) |
| `datasets`, `datasets_24g` | gpu7, A6000 | Table 6, selector (held-out set) |
| `datasets_cpu` | gpu7, CPU | CPU vs GPU on the datasets; `datasets_cpu_hostload_20261207` is the discarded run under host load |
| `same_session_20261207/{vs_n,vs_d,vs_k}` | gpu7, A6000 | in-memory / S3 rerun beside the baselines (within 2.6%) |
| `popcorn10_vs_n`, `popcorn10_vs_d`, `popcorn10_vs_d26`, `popcorn10_datasets` | gpu7, A6000 | Popcorn medians of 10 runs (Fig. 4, Tables 2, 4, 6) |
| `a6000_v3_cliff`, `a6000_v0` | gpu7, A6000 | Table 1 (S3 v0-v3, from `a6000_v0`) |
| `a6000_v3_lowd`, `a6000_v3_psweep`, `a6000_v3pad` | gpu7, A6000 | S3 at low d, split factor P, padding to a multiple of 4 |
| `skew_frozen`, `skew_free` | gpu7, A6000 | Table 5, skewed clusters |
| `cpu_threads` | gpu7, CPU | Fig. 5 (host load 5-9) |
| `cpu_threads_default`, `_close`, `_interleave` | gpu7, CPU | OpenMP pinning / interleave comparison (host load 41-51) |
| `4070ti_v3_*` | RTX 4070 Ti | S3 v3 development timings |
| `nsys_a6000` | gpu7, A6000 | Fig. 2, S2 copy/compute overlap: `cuda_gpu_trace` CSV exports for `scripts/s2_timeline.py` (nbuf = 3, copies only, and nbuf = 1 with its run log) |
| `ncu_4070ti` | RTX 4070 Ti | S3 v1/v2 counters (Section 3.3): Nsight Compute CSV exports, `stalls.txt` |
| `campaign_20261208` | gpu7 | batch scripts, logs, build diffs, analysis scripts and calibrated profile of the 2026-12-08 campaign |
| `phase*.sh`, `phase*.log`, `batch_*.log`, `plots.sh` | gpu7 | batch scripts and logs of the 2026-12-05..07 campaigns |

Three runs that back the Results section were made by hand, not by
`sweep.py`, so they have no `runs.csv`. They are kept whole instead (small
per-run JSON reports and logs):
- `check_datasets_20261207`: label agreement with the double-precision
  reference (`kkm --check`);
- `4070ti_v3_ncu`: S3 v3 counters and the 4070 Ti v2 -> v3 timings;
- `4070ti_s3_timing`: the S3 v1/v2 timings on the 4070 Ti.

The 4090 probes and the sanitizer runs (Challenges, correctness) are only
in RESULTS.md and the full copy. The raw files of the `s2_overlap` ablation
(three buffers 5.7% faster at n = 100k) are lost; its table in RESULTS.md is
the only record.

## Rebuilding the report's figures

```bash
python3 report/figures/make_data.py   # runs.csv from here; roofline from results/
cd report && make
```

Without the per-run JSON reports in `results/vs_d`, `vs_n` and `large_n`,
`make_data.py` keeps the committed `roofline_*.dat`.

After new runs, collect the sweep in `results/`
(`scripts/collect.py results/<sweep>`), copy its `runs.csv` (and any batch
scripts and logs) into `experiments/archive/<sweep>/`, then rerun
`make_data.py` and `make`.

**2026-12-22 campaign** (gpu7, A6000, GPUs 2–5 one job each; RESULTS.md
2026-12-22): `flash2_datasets`, `flash2_vs_d` (FlashKKM with
`POPCORN_FLASH_STAGES=2`), `vs_d_k50`, `popcorn10_vs_d_k50`, `s3_split_a6000`
(`auto/`: the reports that record the automatically chosen P),
`datasets_cpu_k50`, `nsys_s3_breakdown` (Nsight Systems kernel sums + JSON
reports), `campaign_20261222` (batch scripts and logs). `nsys_s1_breakdown`
(2026-12-23, GPU 0): S1 row/column and in-memory kernel time per iteration
(Section 5.2); `per_iteration.py` needs the trace CSVs, which stay on gpu7. Also
`check_datasets_20261206`: the 2026-12-06 `kkm --check` reports (Acoustic,
MNIST; its Letter is the older n=15000 file).
