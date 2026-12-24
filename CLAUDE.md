# NYCU PP-f26 — Memory-Scalable Kernel K-means on a Single GPU

Course project for Parallel Programming (NYCU, PP-f26). The goal is to run exact
Kernel K-means when the `n x n` kernel matrix `K` does not fit in GPU memory, on a
**single** GPU, and to quantify what each approach costs.

Team (sorted by student ID) and division of work:

| Member | Owns |
|---|---|
| 112550009 賴邑城 | S3 fused recomputation kernel, roofline analysis |
| 112550013 周廷威 | S1 and S2, Nsight timeline analysis |
| 112550205 張程翔 | shared framework, OpenMP CPU version, Popcorn baseline, selector + cost model, experiment scripts and plots |

Course site: <https://nycu-sslab.github.io/PP-f26/project/>

## Course deadlines (from the course project page)

| Date | Item |
|---|---|
| Sep 24, 2026 | Group registration (done) |
| **Oct 29, 2026** | **Project proposal due** |
| Weeks 13–16 | Final project presentations; our slot is not yet confirmed |
| 23:59 the day before our talk | Presentation slides due |
| **Dec 28, 2026** | **Final report and source code due** |

Everything is submitted to e-Campus. Late penalty is 15% per day, and weekends
count as a single day.

### What the course requires of each artefact

- **Proposal** — ACM sigconf, the 10 sections in the fixed order we already
  follow. English or Chinese both allowed.
- **Final report** — ACM sigconf, **4 to 8 pages, 9-point font**. Sections:
  title, participants, abstract (≤100 words), introduction, proposed solution,
  how parallelization is done, experimental methodology, experimental results,
  related work, **contributions of each member**, conclusions, references.
- **Presentation** — 10 min talk + 3 min Q&A, strictly timed. Must cover
  changes since the proposal, how parallelism was actually implemented (not
  just which model was used), challenges encountered, and contributions of each
  member. Attendance at all four weeks of presentations is mandatory; missing a
  peer review costs 1 point each, and at least one Slido question across the
  four weeks is required or it is a 5-point deduction.

## Repository layout

```
proposal/
  main.tex          proposal source (ACM sigconf, XeLaTeX)
  refs.bib          bibliography -- 8 entries, all verified; do not add unverified ones
  figures/arch.tex  TikZ block diagram, \input from main.tex
  Makefile          `make` -> main.pdf + Proposal_6.pdf ; `make clean` ; `make purge`
                    submission filename rule is Proposal_<Group_id>.pdf; we are
                    group 6, override with `make GROUP=06`
  .latexmkrc        forces XeLaTeX (pdf_mode = 5)
  hardware.md       hardware report + microbenchmark results + all derived arithmetic
  hwbench/          CUDA microbenchmarks (devinfo, bw_pcie, bw_gpu) + run.sh
src/
  strategy.h        THE interface: SStrategy::setup / compute_S, upper_tiles()
  driver.{h,cu}     full GPU run (upload, setup, iterations, timing) + test hook
  assign.{h,cu}     shared assignment module, Eqs. (2)-(4), D in double
  tile_kernels.*    build a block of K from X; accumulate a block into S
                    by rows (accum_rows) or mirrored columns (accum_cols)
  s_inmem.cu        full K on the GPU (Popcorn layout, our kernels)
  s1_symtiles.cu    upper-triangular tiles on the GPU (stretch goal)
  s2_outofcore.cu   upper-triangular tiles in pinned host RAM, streamed
  s3_fused.cu       fused recomputation, no K stored; --s3-variant 0 atomic,
                    1 sorted columns, 2 sorted + 128x128 core,
                    3 = 2 with L2-aware block order (default; P from cudaDevAttrL2CacheSize),
                    X zero-padded to a multiple of 4 when d % 4 != 0
  cpu_ref.*         OpenMP reference + CPU baseline (double accumulation)
  budget.*          DeviceBudget / HostBudget, BudgetError
  data.*            synthetic blobs, libSVM loader, KKM1 binary, initial labels
  main.cu           `kkm` CLI (--help), prints a summary, --json report
tests/test_kkm.cu   strategies vs CPU reference, assignment rules, budgets
baselines/popcorn/  the real Popcorn (pinned commit, unmodified): build.sh builds it
                    and the driver popcorn_bench.cpp into .popcorn/ (gitignored, with
                    a private CUDA 12.9); README.md: requirements and caveats
experiments/archive/  committed summaries (runs.csv, batch scripts/logs, profiler CSV)
                    of the results the report and RESULTS.md cite; results/<name>
                    there = archive/<name>; full detail stays in results/; README.md
report/             final report (ACM sigconf, XeLaTeX, `make`); figure data from
                    report/figures/make_data.py (runs.csv from experiments/archive,
                    roofline from the JSON reports in results/)
experiments/        sweep specs (*.json) + README.md: how to run, every parameter
                    vs_n, vs_d, vs_k, cpu_threads (gpu7); smoke, cpu_threads_local (laptop)
                    machines.json: cost-model constants per GPU (a6000 = proposal's)
scripts/sweep.py    run a spec through bin/kkm -> results/<name>/<run>.json (resumable)
scripts/collect.py  results/<name>/*.json -> results/<name>/runs.csv, one row per run
scripts/plot.py     runs.csv -> figure (one line per strategy, median over reps);
                    --model MACHINE overlays the cost model's prediction
scripts/roofline.py reports -> roofline figure/table (byte model; A6000 roofs by default)
scripts/costmodel.py  cost model + selector: limits, predict, calibrate, validate,
                    select (stdlib); scripts/test_costmodel.py checks it against
                    the hardware.md numbers
scripts/fetch_datasets.sh  Acoustic, Letter, MNIST, CIFAR-10 from libSVM -> data/*.kkm1
                    (checksums in scripts/datasets.sha256); spec experiments/datasets*.json
scripts/gpu7.sh     sync + build on gpu7, pick the idlest GPU, run one command
                    (syncs into gpu7's ~/NYCU_PP-Final-Project; working on gpu7 itself,
                    use the git clone /home_nfs/yclai/NYCU_PP-Final-Project, results/ there)
scripts/s2_timeline.py  S2 copy/compute overlap from an nsys cuda_gpu_trace CSV
                    (+ --plot timeline). gpu7's installed nsys 2022.1 fails; use 2025.6
                    from NVIDIA's CUDA redist (gpu7: /home_nfs/twchou/nsys, with
                    TMPDIR on /home_nfs; experiments/RESULTS.md has the command)
scripts/kkm_interleave.sh  bin/kkm under numactl --interleave=all (OpenMP NUMA sweep)
scripts/run_sweeps.sh  several specs back to back on one free GPU, detached,
                    with a small placeholder allocation (tools/gpu_hold.cu)
scripts/sanitize_s3.sh compute-sanitizer x4 on small S3 cases (gpu7; not WSL)
                    gpu7's / and /tmp are full: export TMPDIR=/home_nfs/<user>/tmp
                    before building or running there (nvcc fails otherwise)
scripts/pc.sh       build locally, run on the Windows test PC (interim)
tools/fetch_cuda.sh project-local nvcc 12.4 into .cuda/ for GPU-less machines
```

## Building and testing the code

```bash
make                        # bin/kkm, bin/test_kkm for sm_86 (gpu7)
make test                   # needs a GPU; make test-cpu runs without one
make NVCC=.cuda/bin/nvcc ARCH="86 89"   # local compiler, also sm_89
make -B ...                 # needed when only NVCC or ARCH changed: not tracked
./bin/kkm --strategy s2 --synthetic 200000 50 --k 10 --budget-gb 24 --json r.json
```

`kkm` exits 3 and writes `"status": "over_budget"` when a configuration does
not fit; that is an expected result (e.g. in-memory at large n), not a crash.
The JSON report writes doubles at round-trip precision (17 significant
digits, `null` for NaN/Inf) and always records the nominal budgets
(`budget_bytes`, `host_budget_bytes`), also for over-budget runs.

### Running experiments

Full guide, every parameter and option: **`experiments/README.md`**.

**Experiment log: `experiments/RESULTS.md`.** Read it at the start of every
session; it is how a new session catches up. After every measurement, add the
campaign to it (newest first): host (`hostname -f`) and GPU index, build
(commit + `git diff HEAD | sha1sum`), workload, foreign GPU load before each
run, results, and any runs discarded and why. Several sessions on different
cplab machines share this NFS working tree, so re-read the file right before
editing and edit sections in place rather than rewriting it.

```bash
python3 scripts/sweep.py experiments/vs_n.json --dry-run   # list the runs first
scripts/gpu7.sh python3 scripts/sweep.py experiments/vs_n.json
python3 scripts/collect.py results/vs_n                     # -> results/vs_n/runs.csv
python3 scripts/plot.py results/vs_n/runs.csv --x n --filter p_budget_gb=24 \
    --logx --logy -o plots/vs_n_24g.pdf
```

- A spec is `{"name", "reps", "timeout_s", "base": {...}, "grid": {...}}`; the
  grid is a Cartesian product over kkm parameters (see `scripts/sweep.py`).
- Every run report gets a `meta` object: parameters, exit code, git commit,
  and the GPU utilization/memory and host load **right before and after** the
  run. A GPU run that starts with utilization >= 10% is flagged `contended`,
  and `plot.py` drops it (etiquette rule 4). Rerun those once the GPU is idle.
- The sweep resumes: runs already `ok`/`over_budget` are skipped. Repetitions
  are interleaved so drift on the shared machine does not hit one config.
- Iteration times in `runs.csv` (`iter_ms_med`, `s_ms_med`) are medians over
  iterations 2..N; iteration 1 is kept apart as `iter_ms_first` (warm-up).
- Cost model vs measurements: `scripts/costmodel.py` (stdlib; section in
  `experiments/README.md`). Calibrate on one sweep, validate on another;
  never check a fit on the runs it was fitted to.
- `results/`, `plots/` and `*.csv` are git-ignored. For results the report or
  a *final* RESULTS.md entry cites, commit the summary into
  `experiments/archive/` (`runs.csv`, batch scripts and logs, profiler CSV
  exports); the per-run reports stay in `results/`.
- Python 3.8+ stdlib for `sweep.py`/`collect.py`; `plot.py` needs matplotlib.

### Contract for a strategy (S3 plugs in here)

- Implement `SStrategy` in `src/s3_*.cu`, add a `make_s3` factory line in
  `src/strategy.cu`, add the file to `LIB_SRCS` and `"s3"` to the strategy
  lists in `tests/test_kkm.cu`.
- `X` is n x d fp32 row-major on the device (driver-owned); `S` is n x k fp32
  row-major; labels are `int[n]`. `compute_S` must overwrite every entry of
  `S` (the test poisons it first) and be complete with respect to the stream
  it is given.
- Allocate device memory only through `ctx.dev`, pinned host memory only
  through `ctx.host`, so budgets are enforced.
- Kernel function: `kernel_from_dot` in `src/common.h`, `(x.y + 1)^2`.
- Initial labels: `initial_labels(n, k, seed ^ 0x5eed)`; empty clusters are
  excluded from the argmin; ties go to the smallest cluster index.

## Building the proposal

**XeLaTeX is mandatory** — the author names are Chinese and are typeset with
xeCJK + the Noto CJK TC fonts. pdfLaTeX will not compile this document.

```bash
export PATH="$HOME/.TinyTeX/bin/x86_64-linux:$PATH"
cd proposal && make
```

TeX Live 2026 is installed per-user via TinyTeX at `~/.TinyTeX` (there is no
root on this machine and no system TeX). If a package is missing:
`tlmgr install <pkg>`.

Before declaring a build good, check `proposal/main.log` for:
`Overfull \hbox`, `LaTeX Warning: Citation`, `LaTeX Warning: Reference`.
The current build has **zero** of each and is 4 pages; keep it that way.

## Hardware: `gpu7.cplab.cs.nycu.edu.tw`

Shared server. **10x RTX A6000 (48 GB, cc 8.6, 84 SMs, PCIe Gen4 x16)**,
2x Xeon Gold 6448Y (64c/128t), 1007 GiB RAM. CUDA toolkit 12.4 at
`/usr/local/cuda-12.4`; compile with `-arch=sm_86`.

### Shared-machine etiquette — follow this every time

Other students run long jobs on most GPUs. **Course rule (from the professor):
use at most one GPU at a time** — never run jobs on two cards concurrently,
including from different team members' sessions. `scripts/gpu7.sh` runs one
job on one card. Before any GPU work:

1. Run `nvidia-smi`, pick the GPU with the **lowest utilization** and most free
   memory, and set `CUDA_VISIBLE_DEVICES` to it. `proposal/hwbench/run.sh` does
   this automatically.
2. **Re-check immediately before the run**, not just once — a GPU that was idle
   during the survey can be claimed seconds later. This already happened once:
   GPU 0 was taken mid-session and the device-bandwidth numbers dropped from
   679 GB/s to as low as 444 GB/s. We re-ran on an idle GPU.
3. Keep exploratory runs short and the allocation small. Free everything
   (`cudaDeviceReset()`) before exiting.
4. Record the foreign utilization that was present during any measurement, and
   say so in writing. A number taken under contention is not a measurement.

## Project invariants

- **Never derive limits from observed free GPU memory.** It depends on other
  users. Use a configurable budget with 10% headroom: `M_gpu = 0.9 * M_budget`,
  evaluated at both 24 GB and 48 GB. The implementation must enforce this budget
  so experiments are reproducible. Host budget is `0.8 *` *available* RAM.
- **Hand-written CUDA only.** The course forbids relying on libraries that
  supply the parallelism. cuSPARSE / cuBLAS / RAFT may appear *only* inside the
  Popcorn baseline we compare against (`baselines/popcorn/`, Popcorn's own code).
- **Build Popcorn with CUDA 12.9, never gpu7's 12.4**: its authors report an
  illegal memory access in the cuSPARSE SpMV on 12.4. `baselines/popcorn/build.sh
  --fetch-cuda` installs 12.9 into `.popcorn/`; on gpu7 it was built against the
  system `/usr/local/cuda-12.9` with g++-13 (2026-12-07). **Run it with
  `LD_LIBRARY_PATH` unset**: gpu7's login profile points it at 12.4's lib64, which
  overrides Popcorn's RUNPATH and brings the crash back. `sweep.py` unsets it for
  the `popcorn*` strategies; do it yourself (`env -u LD_LIBRARY_PATH`) when you
  call `popcorn_bench` directly. Compare Popcorn on
  `iter_ms_mean` (it has no per-iteration times); its budget is imposed by a
  ballast allocation. Details: `baselines/popcorn/README.md`.
- **Do not invent numbers.** Measured, derived and assumed quantities are
  labelled separately in `hardware.md`. Today `B_pcie = 26.25 GB/s` and
  `B_gpu = 679.35 GB/s` are measured; `F_eff = 0.5 * F_peak = 19.35 TFLOP/s` is
  an **assumption** because the fused kernel does not exist yet. Replace it with
  a measurement as soon as the kernel runs, then update every number in
  `hardware.md` Section 4 and in `main.tex` Section 6 that depends on it.
- No algorithm results exist yet. Everything in the proposal is phrased as
  *expected* or *predicted*; keep it that way until there are real timings.
- Fixed 30 iterations per clustering run, matching the Popcorn evaluation, so
  timings compare like with like.
- Core deliverables are the shared framework, the CPU reference, S2 and S3.
  **S1 and the automatic selector are stretch goals**, and the proposal says so.
- Bellavita et al. 2026 (arXiv:2601.17136), "Communication-Avoiding Linear
  Algebraic Kernel K-Means on GPUs", is the Popcorn authors' own follow-up: it
  solves the same memory limit with **multi-GPU** distributed algorithms and
  mentions a single-GPU sliding-window baseline that recomputes kernel blocks.
  Our niche is the single-GPU case; cite and position against it everywhere.
- Popcorn's repository gained **FlashKKM** on 2026-09-28: kernel blocks recomputed
  every iteration on tensor cores (TF32/FP16, CUTLASS), K never stored, the same
  idea as S3. Cite it as related work. S3 differs: hand-written FP32, exact. It runs
  as the baseline strategies `popcorn_flash` / `popcorn_flash_fp16`. On sm_86/sm_89
  it needs `POPCORN_FLASH_STAGES=2` for d >= 384 (TF32) / 768 (FP16): Popcorn's
  3-stage variant exceeds the 99 KB shared memory per block there
  (`baselines/popcorn/README.md` caveat 4).

## The four strategies (all compute the same `S`, `n x k`)

| | storage for `K` | bound by |
|---|---|---|
| In-memory | `4n^2` on GPU | GPU memory |
| S1 symmetric tiles | `2n^2` on GPU | GPU memory (only a `sqrt(2)` gain); **stretch goal** |
| S2 out-of-core | `2n^2` in pinned host RAM, streamed | PCIe bandwidth |
| S3 fused recompute | none; `O(nd + nk)` total | FP32 throughput |

Cost model: `T_in-mem ~ 4n^2/B_gpu`, `T_S2 ~ 2n^2/B_pcie`, `T_S3 ~ 2n^2 d/F_eff`.
Crossovers: S3 beats S2 when `d < F_eff/B_pcie = 737`; S3 beats in-memory when
`d < 2*F_eff/B_gpu = 57`. The `d < 57` crossover is the interesting claim — it
sits among real datasets (Acoustic `d=50`, Letter `d=16`, both below; MNIST
`d=780` above). Popcorn's table prints Letter as `d=26`, which is its number
of classes: the libSVM page and our converted `letter.scale.tr` (n=10,500, the
n Popcorn reports) both have 16 features. The submitted proposal says 26; the
report must say 16. `scripts/costmodel.py` implements these
formulas (`--leading` reproduces them exactly), an S1 term (`4n^2/B_gpu`, ours),
exact memory per strategy, and the selector.

## Conventions

- Capacities use `1 GB = 2^30 B`; bandwidths use decimal `GB/s` as measured.
  State which one you mean.
- `\todo{...}` renders red in the PDF. Use it for anything unresolved rather
  than silently guessing, and list the open ones when reporting a build.
- The proposal must keep its 10 required sections in the course-mandated order.
