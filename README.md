# Memory-Scalable Kernel K-means on a Single GPU

NYCU Parallel Programming (PP-f26) final project, group 6: 賴邑城, 周廷威, 張程翔.

Exact Kernel K-means needs the `n x n` kernel matrix `K`, which soon exceeds
GPU memory. This repository implements four ways to handle `K` on one GPU, with
hand-written CUDA kernels, and measures what each one costs:

| `--strategy` | where `K` lives |
|---|---|
| `inmem` | all of it in GPU memory |
| `s1` | the upper triangle in GPU memory |
| `s2` | the upper triangle in pinned host memory, streamed every iteration |
| `s3` | nowhere: recomputed every iteration |

`cpu` is the OpenMP version. Results: [report](report/main.pdf),
[slides](presentation/PP-F26_Group6_Slides.pdf),
[experiment log](experiments/RESULTS.md).

## Requirements

- Linux (or WSL2) and an NVIDIA GPU of compute capability 8.6 or newer. The
  report's numbers come from an RTX A6000 (48 GB).
- CUDA toolkit 12.4 (`nvcc`), GCC with OpenMP, GNU make. Without a CUDA toolkit,
  `tools/fetch_cuda.sh` puts nvcc 12.4 into `.cuda/` (needs `curl` and `jq`).
- Python 3.8+ for the scripts, standard library only; `scripts/plot.py` also
  needs matplotlib.
- For the report: TeX Live with XeLaTeX, latexmk, `acmart`, `xeCJK`, `pgfplots`,
  and the Noto CJK TC fonts.

## Build and test

```bash
make                                      # bin/kkm and bin/test_kkm for sm_86
make NVCC=.cuda/bin/nvcc ARCH="86 89"     # or: local compiler, RTX 40 series too
make test                                 # needs a GPU
make test-cpu                             # no GPU needed
```

With `NVCC` or `ARCH` set, pass the same values to `make test`. Use `make -B`
when only these two change.

## Run

```bash
for s in inmem s1 s2 s3; do
  ./bin/kkm --strategy $s --synthetic 20000 50 --k 10 --budget-gb 8 --json $s.json
done
./bin/kkm --strategy s3 --synthetic 20000 50 --k 10 --budget-gb 8 --check   # compare with the CPU reference
./bin/kkm --help
```

`--budget-gb` caps GPU memory (90% of it is usable). A configuration that does
not fit exits with status 3 and is reported as `over_budget`.

## Datasets

```bash
scripts/fetch_datasets.sh                 # Letter, Acoustic, MNIST, CIFAR-10 -> data/*.kkm1
scripts/fetch_datasets.sh letter          # or only some
./bin/kkm --strategy s3 --input data/letter.kkm1 --k 10 --budget-gb 8
```

The files come from the libSVM site and are checked against
`scripts/datasets.sha256`.

## Reproduce the experiments

```bash
python3 scripts/sweep.py experiments/smoke.json     # a small sweep; the report's specs are in experiments/
python3 scripts/collect.py results/smoke            # -> results/smoke/runs.csv
python3 scripts/plot.py results/smoke/runs.csv --x n --logx --logy -o plots/smoke.png
```

Every spec and option is described in [experiments/README.md](experiments/README.md).
The Popcorn and FlashKKM baselines have their own requirements (CUDA 12.9), see
[baselines/popcorn/README.md](baselines/popcorn/README.md).

## Rebuild the report

The measurements behind the report are committed in
[experiments/archive/](experiments/archive/README.md), so this needs no GPU:

```bash
python3 report/figures/make_data.py       # archive -> report/figures/data/*.dat
cd report && make -B                      # -> main.pdf, Report_6.pdf (-B: main.pdf is committed)

# cost model: limits and crossovers with the calibrated constants, checked on the n sweep
cd .. && python3 scripts/costmodel.py limits --machine experiments/a6000_measured_popcorn.json
python3 scripts/costmodel.py validate experiments/archive/vs_n/runs.csv --machine experiments/a6000_measured_popcorn.json
```

## Layout

| path | contents |
|---|---|
| `src/`, `tests/` | strategies, driver, CPU reference; tests |
| `scripts/` | sweeps, collection, plots, cost model, dataset download |
| `experiments/` | sweep specs, results log, archived results |
| `baselines/popcorn/` | driver and build script for Popcorn |
| `proposal/`, `report/`, `presentation/` | the three deliverables; `proposal/hardware.md` has the hardware measurements |
