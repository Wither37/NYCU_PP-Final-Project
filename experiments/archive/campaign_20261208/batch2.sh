#!/usr/bin/env bash
# Run 1 (skewed initial labels), after batch.sh (PID given) has finished.
set -u
L=/home/yclai/kkm_20261208
D=/home/yclai/kkm_dev
while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "### batch2 start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
export TMPDIR=$L/tmp PATH=/usr/local/cuda-12.4/bin:$PATH
export KKM_GIT="b005b31-dirty (diff f8338b6d: 2026-12-07 tree + sweep clock probe + init-skew/record-sizes/freeze-labels)"
pick() {
  nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
    | awk -F', *' '$2 < 10 && $3 >= 47104' | sort -t, -k2,2n -k3,3nr | head -1 | cut -d, -f1 | tr -d ' '
}
GPU=""
for i in $(seq 1 60); do GPU=$(pick); [ -n "$GPU" ] && break; sleep 60; done
[ -n "$GPU" ] || { echo "no idle GPU"; exit 3; }
export CUDA_VISIBLE_DEVICES=$GPU
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/# /'
echo "### GPU tests on GPU $GPU $(date +%T)"
$L/bin/test_kkm_skew > $L/test_skew.log 2>&1; rc=$?
tail -3 $L/test_skew.log
[ $rc -eq 0 ] || { echo "### tests failed rc=$rc; not running the skew sweeps"; exit 1; }
cd $D
SWEEP_ARGS="--kkm $L/bin/kkm_skew --out $L/results" scripts/run_sweeps.sh \
  experiments/skew_frozen.json experiments/skew_frozen_s3v0.json experiments/skew_free.json
echo "### batch2 done rc=$? $(date -Is)"
