#!/usr/bin/env bash
# 2026-12-22 campaign: FlashKKM with POPCORN_FLASH_STAGES=2 (sm_86 smem limit), k=50 d sweep, CPU k=50/100.
set -u
cd /home_nfs/yclai/kkm_20261222
export TMPDIR=/home_nfs/yclai/tmp PATH=/usr/local/cuda-12.4/bin:$PATH
export KKM_GIT="40897e7 (frozen copy /home_nfs/yclai/kkm_20261222)"
export POPCORN_FLASH_STAGES=2
echo "# $(date -Is) $(hostname -f) POPCORN_FLASH_STAGES=$POPCORN_FLASH_STAGES"
GPU=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
      | awk -F", *" "\$2 < 10 && \$3 >= 47000" | sort -t, -k2,2n -k3,3nr | head -1 | cut -d, -f1 | tr -d " ")
[ -n "$GPU" ] || { echo "no idle GPU"; exit 3; }
export CUDA_VISIBLE_DEVICES=$GPU
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed "s/^/# /"
echo "=== test_kkm GPU $GPU $(date +%T)"
./bin/test_kkm 2>&1 | tail -3
scripts/run_sweeps.sh experiments/flash2_datasets.json experiments/flash2_vs_d.json \
  experiments/vs_d_k50.json experiments/popcorn10_vs_d_k50.json
unset CUDA_VISIBLE_DEVICES
echo "=== cpu $(date +%T) host load $(cut -d" " -f1-3 /proc/loadavg)"
python3 scripts/sweep.py experiments/datasets_cpu_k50.json --settle-s 3
echo "=== all done $(date +%T)"
