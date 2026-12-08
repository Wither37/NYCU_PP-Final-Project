#!/usr/bin/env bash
# Phase 3b: the safe remainder of large_n. S2 at n >= 500k is NOT run: S2's
# host budget is enforced per pinned chunk, so an over-budget S2 run pins up to
# the whole host budget (~430 GiB) before failing.
set -u
cd ~/NYCU_PP-Final-Project
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp
export KKM_GIT="a3d8b1b-dirty (diff 67220eff: default s3 v3)"
echo "##### phase3b start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"; free -g | head -2
MIN_FREE_GIB=10 SWEEP_ARGS="--only strategy=s3" scripts/run_sweeps.sh experiments/large_n.json 2>&1 | grep -v '^\['
MIN_FREE_GIB=10 SWEEP_ARGS="--only strategy=s2 --only n=300000" scripts/run_sweeps.sh experiments/large_n.json 2>&1 | grep -v '^\['
MIN_FREE_GIB=10 SWEEP_ARGS="--only n=300000,500000,1000000 --only strategy=s3 --rerun-contended" scripts/run_sweeps.sh experiments/large_n.json 2>&1 | grep -E '^#|^===|CONTENDED'
echo "##### phase3b done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"; free -g | head -2
