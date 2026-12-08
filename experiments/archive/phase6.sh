#!/usr/bin/env bash
# Phase 6 (2026-12-07): our inmem and S3 again on the vs_n / vs_d / vs_k grids, same
# session and card class as the Popcorn runs, into results/same_session_20261207/.
set -u
cd /home_nfs/yclai/NYCU_PP-Final-Project
unset LD_LIBRARY_PATH
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp
export KKM_GIT="e018546-dirty (diff a5341cbb: uncommitted docs, popcorn build.sh lib64 fix, datasets.sha256)"
P=$(cat results/phase5.pid); while kill -0 "$P" 2>/dev/null; do sleep 60; done
echo "##### phase6 start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
for try in $(seq 1 36); do
  g=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
      | awk -F', *' '$2 < 10 && $3 >= 47104' | sort -t, -k2,2n -k3,3nr | head -1 | cut -d, -f1 | tr -d ' ')
  [ -n "$g" ] && break
  echo "# $(date +%T) no idle GPU, waiting"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/#   /'
  sleep 1200
done
[ -n "${g:-}" ] || { echo "gave up waiting for a GPU"; exit 3; }
A="--out results/same_session_20261207 --only strategy=inmem,s3"
CUDA_VISIBLE_DEVICES=$g SWEEP_ARGS="$A" scripts/run_sweeps.sh experiments/vs_n.json experiments/vs_d.json experiments/vs_k.json 2>&1 | grep -vE ': ok \(|: over_budget \('
CUDA_VISIBLE_DEVICES=$g SWEEP_ARGS="$A --rerun-contended" scripts/run_sweeps.sh experiments/vs_n.json experiments/vs_d.json experiments/vs_k.json 2>&1 | grep -vE ': ok \(|: over_budget \('
echo "##### phase6 done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
