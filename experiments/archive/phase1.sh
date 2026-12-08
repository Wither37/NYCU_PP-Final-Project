#!/usr/bin/env bash
# Phase 1 on gpu7 after the non-S3 batch: one GPU, placeholder held throughout.
# Runs from ~/NYCU_PP-Final-Project; logs to results/phase1.log.
set -u
cd ~/NYCU_PP-Final-Project
export PATH=/usr/local/cuda-12.4/bin:$PATH
# / (and /tmp) on gpu7 is 100% full: temp files go to the NFS
export TMPDIR=/home_nfs/yclai/tmp; mkdir -p "$TMPDIR"
make -s -j16 || exit 1
[ -x bin/gpu_hold ] && [ ! tools/gpu_hold.cu -nt bin/gpu_hold ] || nvcc -O2 -o bin/gpu_hold tools/gpu_hold.cu
GPU=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
      | awk -F', *' '$2 < 10 && $3 >= 47104' | sort -t, -k2,2n -k3,3nr | head -1 | cut -d, -f1 | tr -d ' ')
[ -n "$GPU" ] || { echo "no free GPU"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; exit 3; }
export CUDA_VISIBLE_DEVICES=$GPU
echo "# $(date -Is) phase1 on GPU $GPU, load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/# /'
./bin/gpu_hold 256 8 & HOLD=$!
trap 'kill $HOLD 2>/dev/null; wait $HOLD 2>/dev/null' EXIT

echo "=== sanitizers (v3 with padding) $(date +%T)"
scripts/sanitize_s3.sh 3 results/sanitizer_a6000_pad | tail -40

echo "=== hwbench $(date +%T)"
( cd proposal/hwbench && make -s && ./devinfo && echo "--- bw_gpu" && ./bw_gpu 5 \
  && echo "--- fma" && ./fma 5 \
  && nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit --format=csv,noheader -i "$GPU" \
  && echo "--- bw_cache" && ./bw_cache 5 ) 2>&1

echo "=== nsys test (S2, CUDA trace only) $(date +%T)"
NSYS=/opt/nvidia/nsight-systems/2022.1.3/bin/nsys
NS=/home_nfs/yclai/kkm_nsys; mkdir -p $NS
$NSYS profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true \
  -o $NS/s2_n40k_d50 ./bin/kkm --strategy s2 --synthetic 40000 50 --k 10 --iters 3 2>&1 | tail -15
ls -la $NS
$NSYS stats --report gputrace --format csv $NS/s2_n40k_d50.qdrep 2>&1 | head -5 \
  || $NSYS stats --report gputrace --format csv $NS/s2_n40k_d50.nsys-rep 2>&1 | head -5

echo "=== padding check $(date +%T)"
python3 scripts/sweep.py experiments/a6000_v3pad.json --settle-s 3 | tail -2
echo "=== phase1 done $(date +%T)"
