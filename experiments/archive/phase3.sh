#!/usr/bin/env bash
# Phase 3: crossover refinement + large n. One GPU at a time.
set -u
cd ~/NYCU_PP-Final-Project
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp
export KKM_GIT="a3d8b1b-dirty (diff 67220eff: default s3 v3)"
echo "##### phase3 start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"; free -g | head -2
step() {
  local min=$1 wait=$2; shift 2
  local t=0
  while :; do
    MIN_FREE_GIB=$min SWEEP_ARGS="" scripts/run_sweeps.sh "$@" 2>&1 | grep -v '^\['
    rc=${PIPESTATUS[0]}; [ "$rc" -ne 3 ] && break
    [ $t -ge "$wait" ] && { echo "### gave up waiting for a GPU"; return 3; }
    sleep 300; t=$((t + 5))
  done
  MIN_FREE_GIB=$min SWEEP_ARGS="--rerun-contended" scripts/run_sweeps.sh "$@" 2>&1 | grep -v '^\[' | grep -E '^#|^===|CONTENDED'
}
step 10 120 experiments/xover_inmem.json experiments/xover_s2.json experiments/large_n.json
echo "##### phase3 done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
