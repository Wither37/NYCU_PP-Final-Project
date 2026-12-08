#!/usr/bin/env bash
# Phase 4: k=50 crossover sweep, then same-clustering check on the real datasets.
set -u
cd ~/NYCU_PP-Final-Project
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp
export KKM_GIT="a3d8b1b-dirty (diff 67220eff: default s3 v3)"
echo "##### phase4 start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
MIN_FREE_GIB=10 scripts/run_sweeps.sh experiments/xover_k50.json 2>&1 | grep -v '^\['
MIN_FREE_GIB=10 SWEEP_ARGS="--rerun-contended" scripts/run_sweeps.sh experiments/xover_k50.json 2>&1 | grep -E '^# done|CONTENDED'
GPU=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
      | awk -F', *' '$2 < 10 && $3 >= 47104' | sort -t, -k2,2n -k3,3nr | head -1 | cut -d, -f1 | tr -d ' ')
[ -n "$GPU" ] || { echo "no free GPU for checks"; exit 3; }
export CUDA_VISIBLE_DEVICES=$GPU
./bin/gpu_hold 256 8 & HOLD=$!
trap 'kill $HOLD 2>/dev/null; wait $HOLD 2>/dev/null' EXIT
mkdir -p results/check_datasets
echo "=== checks on GPU $GPU $(date +%T), host load $(cut -d' ' -f1-3 /proc/loadavg)"
for ds in letter acoustic mnist; do
  for st in inmem s1 s2 s3; do
    u=$(nvidia-smi -i $GPU --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    ./bin/kkm --input data/$ds.kkm1 --strategy $st --k 10 --seed 1 --budget-gb 48 --threads 32 --check \
      --json results/check_datasets/${ds}_${st}.json > results/check_datasets/${ds}_${st}.log 2>&1
    echo "$ds $st exit=$? gpu_util_before=$u $(grep 'check vs cpu' results/check_datasets/${ds}_${st}.log)"
  done
done
echo "##### phase4 done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
