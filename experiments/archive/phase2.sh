#!/usr/bin/env bash
# Phase 2 on gpu7: S3 parts of vs_k/vs_d/vs_n (default v3), datasets, then
# cpu_threads. One GPU at a time; each step waits (up to a limit) for a free
# card, then a second pass reruns any runs flagged contended.
set -u
cd ~/NYCU_PP-Final-Project
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp
export KKM_GIT="a3d8b1b-dirty (diff 67220eff: default s3 v3)"

# step MIN_FREE_GIB MAX_WAIT_MIN SWEEP_ARGS specs...
step() {
  local min=$1 wait=$2 args=$3; shift 3
  local t=0
  while :; do
    MIN_FREE_GIB=$min SWEEP_ARGS="$args" scripts/run_sweeps.sh "$@" 2>&1 | grep -v '^\['
    rc=${PIPESTATUS[0]}
    [ "$rc" -ne 3 ] && break
    [ $t -ge "$wait" ] && { echo "### gave up waiting for a GPU (>= $min GiB) after $t min"; return 3; }
    sleep 300; t=$((t + 5))
  done
  MIN_FREE_GIB=$min SWEEP_ARGS="$args --rerun-contended" scripts/run_sweeps.sh "$@" 2>&1 | grep -v '^\[' | grep -E '^#|^===|CONTENDED'
}

echo "##### phase2 start $(date -Is)"
step 8 180 "--only strategy=s3" experiments/vs_k.json experiments/vs_d.json experiments/vs_n.json
step 23 180 "--only budget_gb=24" experiments/datasets.json
step 46 360 "--only budget_gb=48" experiments/datasets.json
echo "##### cpu_threads $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
python3 scripts/sweep.py experiments/cpu_threads.json 2>&1 | grep -v '^\['
echo "##### phase2 done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
