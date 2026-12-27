# Popcorn baseline

The proposal compares against **Popcorn** (Bellavita et al., PPoPP 2025):
kernel k-means that stores the full `n x n` kernel matrix on the GPU and uses
cuSPARSE / cuBLAS. Our `inmem` strategy uses Popcorn's memory layout with our own
kernels; it is **not** Popcorn. This directory runs Popcorn itself, unmodified,
on exactly the inputs `bin/kkm` uses, and reports in kkm's format, so
Popcorn is just more strategies in `scripts/sweep.py`.

| File | What it is |
|---|---|
| `build.sh` | fetches Popcorn at a pinned commit (and optionally CUDA 12.9.1), builds it and the driver into `.popcorn/`, then runs a smoke test |
| `popcorn_bench.cpp` | the driver: our data loading and initial labels (`src/data.cpp`), Popcorn's `popcorn::fit`, a budget enforced by ballast, a kkm-style JSON report |

Status: built and checked only on a laptop (RTX 4060 Laptop, sm_89, WSL,
CUDA 12.9.1, g++ 13). **Nothing has run on gpu7 yet**; see
[Before the first run on gpu7](#before-the-first-run-on-gpu7).

Libraries: cuSPARSE, cuBLAS and RAFT are allowed here and only here
(`CLAUDE.md`, project invariants): this is the baseline, not our code.

## Quick start

```bash
make                                          # bin/kkm, used by the smoke test
baselines/popcorn/build.sh --fetch-cuda       # first time: about 10 min + downloads
.popcorn/bin/popcorn_bench --help
.popcorn/bin/popcorn_bench --synthetic 20000 50 --k 10 --strategy popcorn

# on gpu7 (gpu7.sh syncs, runs make, picks a GPU, then runs the command)
scripts/gpu7.sh baselines/popcorn/build.sh --fetch-cuda
scripts/gpu7.sh python3 scripts/sweep.py experiments/vs_n_popcorn.json
```

The smoke test at the end of `build.sh` runs Popcorn and `bin/kkm --strategy
inmem` on the same synthetic input and fails unless their objectives agree to
1e-5 (measured on the laptop: 1.3e-7). It is also the check for the CUDA 12.4
bug below. Rerunning `build.sh` takes seconds; it reconfigures only when the
toolkit, compiler or architecture changes.

## Requirements

| Need | Why | Check |
|---|---|---|
| **CUDA 12.9 (or 12.2), not 12.4** | Popcorn's authors report that with CUDA 12.4 the cuSPARSE SpMV fails with an illegal memory access from the second iteration on (Popcorn's `README` and `CMakeLists.txt`; we have not reproduced it). **gpu7's system toolkit is 12.4**, so `--fetch-cuda` puts a private CUDA 12.9.1 in `.popcorn/cuda-12.9` (no root; gpu7's driver 580 supports 12.9). `build.sh` refuses 12.4 | `nvcc --version` |
| cuBLAS, cuSPARSE, cuSOLVER, cuRAND headers and libraries | Popcorn and the RAFT headers include them | `--fetch-cuda` installs them |
| Network access to `developer.download.nvidia.com` and `github.com` | CUDA archives (`--fetch-cuda`, about 3 GB); the Popcorn source; and **every first configure** downloads the RAFT 24.08, RMM, CCCL and CUTLASS headers | `curl -sI https://github.com` |
| cmake >= 3.24 | Popcorn's `CMakeLists.txt` | `cmake --version`; if too old: `python3 -m pip install --user cmake` (`build.sh` looks in `~/.local/bin`) |
| GCC <= 14 | the newest host compiler CUDA 12.9 supports | `gcc --version`; set `POPCORN_CXX` to pick one |
| git, curl, tar with xz, python3 | fetching and checking | |
| About 6 GB of disk in `.popcorn/` | CUDA 12.9 is most of it (more while it downloads) | `df -h .` |
| A GPU for the smoke test | `--no-smoke` skips it (for example on a build-only machine) | `nvidia-smi -L` |

Machines with glibc 2.41 or newer (recent Ubuntu, not gpu7) also need a fix to
CUDA's `crt/math_functions.h` (glibc now declares `rsqrt`, `sinpi`, `cospi`
`noexcept`). `build.sh` applies it automatically, but only to its own copy in
`.popcorn/`, never to a system toolkit.

Environment variables: `POPCORN_CUDA` (toolkit path), `POPCORN_ARCH` (default:
from `nvidia-smi`, else 86 = A6000), `POPCORN_CXX`, `JOBS` (default 8). See
`build.sh --help`.

## Which Popcorn

Pinned: `HicrestLaboratory/Popcorn` commit `78dc203c3c67935187f939257bf710aba8420b05`
(`main`, 2026-10-02). Say so in the report.

- The code of the PPoPP paper is the `csr` branch (`fbe5242`, 2024-08). It
  compiles the whole RAFT library, hard-codes the Cray `CC` compiler and NVIDIA
  HPC SDK 23.9 paths, and does not build here without porting. The current
  `main` is a library with RAFT used header-only; its README states that
  `algorithm="popcorn"` is the paper's method. Timings can still differ from the
  paper's (different code version, GPU and CUDA).
- RAFT is fetched from the `branch-24.08` branch, not a fixed commit. That
  branch is the frozen 24.08 release line, but it is a reproducibility gap:
  record the build date with the results.
- `main` no longer has a command-line program, hence our driver.

## How a run is set up

Identical to `bin/kkm`: same input (`--synthetic N D` with the same generator
and seed, `--input` KKM1, `--libsvm`), the same initial labels
(`initial_labels(n, k, seed ^ 0x5eed)`), the polynomial kernel `(x.y + 1)^2`
(gamma 1, coef0 1, degree 2, as in the Popcorn paper), and a fixed number of
iterations (`check_converged = false`, default 30).

| Strategy | Popcorn algorithm | Arithmetic | Memory |
|---|---|---|---|
| `popcorn` | `popcorn`: full K, cuSPARSE SpMM/SpMV | FP32 | about `4n^2` (measured 1.506 GiB at n=20000, 3.371 GiB at n=30000); about `8n^2` while building K when `n/d <= 100`, see below |
| `popcorn_flash` | FlashKKM: recomputes K blocks on tensor cores, never stores K | **TF32** | `O(nd + nk)` |
| `popcorn_flash_fp16` | FlashKKM | **FP16** | `O(nd + nk)` |

## Known issues and caveats

**0. `LD_LIBRARY_PATH` brings CUDA 12.4 back.** `LD_LIBRARY_PATH` takes
precedence over `popcorn_bench`'s RUNPATH. gpu7's login profile sets it to
`/usr/local/cuda-12.4/lib64`, so cuBLAS, cuSPARSE and nvJitLink load from 12.4
and the smoke test fails with `cudaErrorIllegalAddress` (2026-12-07; `ldd
.popcorn/bin/popcorn_bench` shows it). `scripts/sweep.py` removes the variable
for the `popcorn*` strategies. When you run `popcorn_bench` by hand, use
`env -u LD_LIBRARY_PATH .popcorn/bin/popcorn_bench ...`.

**0b. Popcorn's objective is wrong for n > 65,536 (its in-memory path).**
`copy_diag_scal` (`src/kernels/distances.cu:442`) indexes `d_M[tid*n + tid]`
in 32-bit arithmetic, so K's diagonal is read from wrapped positions once
`tid*n >= 2^32`. The diagonal only feeds the constant `sum_i K_ii` added to
the reported score, so the clustering and the timings are unaffected, but
the `objective` in the report is off (Acoustic: 2.77e5 instead of 2.49e6,
negative at k >= 50). Compare objectives only for n <= 65,536. Details and
the check in `experiments/RESULTS.md` (2026-12-07). FlashKKM is not affected.

**1. Popcorn has no memory budget; the driver imposes one with ballast.**
Before calling Popcorn, the driver allocates everything above
`0.9 * --budget-gb` of free memory as one unused block, so Popcorn sees a GPU
of exactly our strategies' limit. An allocation that does not fit then fails
inside Popcorn, and the run is reported `over_budget` (exit 3). Differences from
kkm's `over_budget`, to state in the report:
- kkm refuses *before* running, from its own exact accounting; Popcorn
  *runs until* an allocation fails.
- The limit covers everything Popcorn allocates, including cuBLAS / cuSPARSE /
  RAFT workspaces, while kkm's `device_peak` counts only its own buffers. Popcorn
  therefore gets slightly less room (at n=20000: Popcorn peak 1.81 GB, `inmem`
  1.61 GB).
- If another process holds memory so that less than the limit is free, Popcorn
  gets less than its budget. The driver warns, and the report keeps
  `device_free_before`.
- WSL does not fail an allocation larger than the GPU; it spills into host
  memory and gets about 28 times slower. With ballast, the driver therefore also
  reports `over_budget` when free memory fell below 32 MiB during the run. On
  Linux (gpu7) the allocation simply fails.
- `--no-ballast` lets Popcorn use the whole GPU (for checking only).

**2. Timing is coarser than kkm's.** Popcorn times only its two phases:
- `setup_ms`: upload of X and, for `popcorn`, building K;
- `run_ms`: all iterations, including `run()`'s own buffer allocation.

There are no per-iteration times and no time for S alone. The report gives
`iter_ms_mean = run_ms / iterations` (iteration 1 included), and
`scripts/collect.py` computes the same `iter_ms_mean` for kkm runs (the mean
over all iterations). **Compare Popcorn with the other strategies on
`iter_ms_mean`**; it is empty in `iter_ms_med` and `s_ms_*`. Plot with
`--y iter_ms_mean`.

**3. `device_peak` is sampled, device-wide.** Popcorn does not report memory,
so a thread polls `cudaMemGetInfo` every millisecond. The value is the peak of
the whole GPU's usage minus the usage before the run (context and ballast).
Short-lived peaks between two samples can be missed, and another process's
allocations during the run would be counted. Check `gpu_mem_used_before_mib`
and `contended` in `runs.csv`.

**4. FlashKKM needs `POPCORN_FLASH_STAGES=2` for large d on sm_86 / sm_89.**
Without it the kernel launch fails (`flash_E_kernel launch failed: invalid
argument`, status `error`, exit 2) from **d = 384 with TF32** and **d = 768
with FP16**: measured TF32 d <= 256 ok / 512 fails and FP16 d <= 512 ok / 737
fails on the A6000, TF32 352 / FP16 704 the last ok values on the 4070 Ti.
Cause (found 2026-12-22 in `src/flash/flash_kernel.cu`): `launch_precision`
switches to the 3-stage cp.async pipeline from 12 k-tiles (d_pad >= 384 TF32,
>= 768 FP16), a threshold tuned on the A100. That variant needs ~105.5 KB of
shared memory per block (3 x 32 KB point stages + 8.5 KB one-hot tiles + 1 KB
norms); sm_86 and sm_89 allow at most 99 KB, so `cudaFuncSetAttribute` fails
(its return value is not checked) and the launch is rejected. The 2-stage
variant needs ~78 KB at any d. Popcorn's own override `POPCORN_FLASH_STAGES=2`
forces it: same MMA sequence and precision (stages only set the prefetch
depth), so the result is FlashKKM's; only its tuning differs from what the
authors would pick on an A100. With it MNIST and CIFAR-10 run (campaign
`flash2_*`, experiments/RESULTS.md 2026-12-22). Set it in the environment of
`scripts/sweep.py`; the runs before 2026-12-22 have these points as `error`. Popcorn
is also built without `POPCORN_FLASH_INDEX64`, so FlashKKM needs `n*d` and
`n*k` below 2^31.

**5. FlashKKM is less accurate.** Its objective differs from the FP32
result by about 2.5e-4 (TF32, n=5000, d=50, k=10), against 1e-7 for
`popcorn`, so its labels can differ from the other strategies'.

**6. FlashKKM is related work for S3.** Popcorn's authors added FlashKKM to
the repository on 2026-09-28: the kernel matrix is recomputed block by block
in every iteration and never stored, the same idea as our S3. The report must
cite it and state the difference: S3 is hand-written FP32 on CUDA cores;
FlashKKM uses TF32/FP16 tensor cores through CUTLASS. First laptop numbers
(n=20000, k=10, not for the report) suggest S3 is faster at small d and
FlashKKM at d >= 128, another d crossover worth measuring on gpu7
(`vs_d_popcorn.json`).

**7. Popcorn needs a second n x n buffer when n/d <= 100.** Popcorn builds the
Gram matrix with cuBLAS GEMM when `n/d > 100` and with SYRK otherwise
(`GEMM_THRESHOLD 100` in `src/include/common.h`; the branch is
`init_kernel_mtx` in `src/kernels/kernels.cuh`, about line 659, at 78dc203).
The SYRK path (`init_kernel_mtx_syrk`, about line 604) allocates a temporary
`d_B_tmp` of `n*n` floats next to K, so the peak is about `8n^2`. Measured
(A6000, 2026-12-07): peak / `4n^2` = 1.00 for d <= 256 and 2.01-2.08 for
d >= 512 at n = 40k. So MNIST (n/d = 77) does not fit a 24 GB budget for
Popcorn (13.6 GiB for our in-memory path), while CIFAR-10 (n = 50k) does.
`scripts/costmodel.py` models this rule.

## Report fields

The report has kkm's fields (`status`, `n`, `d`, `k`, `iters`, `seed`, `strategy`,
`budget_bytes`, `device_limit`, `device_peak`, `setup_ms`, `total_ms`,
`objective` with only the final value, `gpu`, `error`), so `collect.py` and
`plot.py` need nothing special. It also has:
- `run_ms`, `iter_ms_mean`, `n_iter`;
- `precision` (`fp32` / `tf32` / `fp16`), `popcorn_commit`, `cuda_runtime`;
- `ballast_bytes`, `device_free_before`;
- `device_peak_seen` when the run failed.

## Sweeps

In a spec, the strategies `popcorn`, `popcorn_flash` and `popcorn_flash_fp16`
run `.popcorn/bin/popcorn_bench` instead of `bin/kkm`. The driver understands
`input`, `libsvm`, `n`/`d`, `centers`, `k`, `iters`, `seed` and `budget_gb`;
kkm-only parameters (`tile`, `nbuf`, `host_budget_gb`, `threads`, S3 options)
are not passed to it. Specs with Popcorn are listed in `experiments/README.md`.

## Before the first run on gpu7

The gpu7 environment has not been checked. Someone with access, please run:

```bash
ssh gpu7 'cmake --version | head -1; gcc --version | head -1; git --version; python3 --version;
          df -h ~ | tail -1; ls -d /usr/local/cuda-12.*;
          curl -sI https://developer.download.nvidia.com | head -1; curl -sI https://github.com | head -1'
scripts/gpu7.sh baselines/popcorn/build.sh --fetch-cuda   # then read its smoke-test lines
```

Then fill in this section (date, what worked, the A6000's FlashKKM d limit)
and the status line at the top.
