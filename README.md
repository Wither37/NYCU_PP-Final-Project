# Memory-Scalable Kernel K-means on a Single GPU

NYCU Parallel Programming (PP-f26) final project, group 6. See `CLAUDE.md`
for the project guide and `proposal/` for the proposal.

```bash
make && make test
./bin/kkm --help

# experiments: what each script does, how to run, what to change -> experiments/README.md
python3 scripts/sweep.py experiments/smoke.json
python3 scripts/collect.py results/smoke
python3 scripts/plot.py results/smoke/runs.csv --x n --logx --logy -o plots/smoke.png

# cost model + selector (proposal Sec. 6): max n, crossovers, predictions
python3 scripts/costmodel.py limits
python3 scripts/costmodel.py predict --n 215373 --d 50 --k 100 --budget-gb 48

# Popcorn baseline: needs CUDA 12.9 (not 12.4), network, cmake >= 3.24 -> baselines/popcorn/README.md
baselines/popcorn/build.sh --fetch-cuda
.popcorn/bin/popcorn_bench --synthetic 20000 50 --k 10 --strategy popcorn
```
