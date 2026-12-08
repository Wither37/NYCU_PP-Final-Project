#!/usr/bin/env bash
# Phase 5 (2026-12-07): after the main batch -- contended reruns, Popcorn on vs_k,
# same-clustering check on the new Letter and CIFAR-10, CPU baseline on datasets.
# One GPU at a time; each step picks an idle one via run_sweeps.sh's rule.
set -u
cd /home_nfs/yclai/NYCU_PP-Final-Project
unset LD_LIBRARY_PATH   # else libpopcorn loads CUDA 12.4's cuSPARSE (illegal address)
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp
export KKM_GIT="e018546-dirty (diff a5341cbb: uncommitted docs, popcorn build.sh lib64 fix, datasets.sha256)"
echo "##### phase5 start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"

pick() {  # idle GPU, >= $1 MiB free; waits (20 min steps, max 12 h) if none
  local need=$1 g t=0
  while :; do
    g=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
        | awk -F', *' -v need=$need '$2 < 10 && $3 >= need' | sort -t, -k2,2n -k3,3nr | head -1 | cut -d, -f1 | tr -d ' ')
    [ -n "$g" ] && { echo "$g"; return 0; }
    echo "# $(date +%T) no idle GPU, waiting" >&2
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/#   /' >&2
    t=$((t+1)); [ $t -gt 36 ] && return 1; sleep 1200
  done
}
sweeps() {  # run_sweeps.sh on one picked GPU
  local g; g=$(pick 47104) || { echo "gave up waiting for a GPU: $*"; return 1; }
  CUDA_VISIBLE_DEVICES=$g scripts/run_sweeps.sh "$@" 2>&1 | grep -vE ': ok \(|: over_budget \('
}

ALL="experiments/datasets.json experiments/datasets_24g.json experiments/vs_n_popcorn.json experiments/vs_d_popcorn.json"
echo "=== 5a contended reruns $(date +%T)"
SWEEP_ARGS="--rerun-contended" sweeps $ALL
echo "=== 5b vs_k popcorn $(date +%T)"
sweeps experiments/vs_k_popcorn.json
SWEEP_ARGS="--rerun-contended" sweeps experiments/vs_k_popcorn.json

echo "=== 5c checks $(date +%T)"
OUT=results/check_datasets_20261207; mkdir -p $OUT
GPU=$(pick 47104) || { echo "no GPU for checks"; exit 3; }
export CUDA_VISIBLE_DEVICES=$GPU
./bin/gpu_hold 256 8 & HOLD=$!
trap 'kill $HOLD 2>/dev/null; wait $HOLD 2>/dev/null' EXIT
echo "checks on GPU $GPU, host load $(cut -d' ' -f1-3 /proc/loadavg)"
for ds in letter cifar10; do
  for st in inmem s1 s2 s3; do
    u=$(nvidia-smi -i $GPU --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
    timeout 7200 ./bin/kkm --input data/$ds.kkm1 --strategy $st --k 10 --seed 1 --budget-gb 48 --threads 32 --check \
      --json $OUT/${ds}_${st}.json > $OUT/${ds}_${st}.log 2>&1
    echo "$ds $st exit=$? gpu_before=[$u] load=$(cut -d' ' -f1 /proc/loadavg) $(grep 'check vs cpu' $OUT/${ds}_${st}.log)"
  done
done
kill $HOLD 2>/dev/null; wait $HOLD 2>/dev/null; trap - EXIT; unset CUDA_VISIBLE_DEVICES

echo "=== 5d cpu baseline on datasets $(date +%T)"
sweeps experiments/datasets_cpu.json
echo "##### phase5 done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
