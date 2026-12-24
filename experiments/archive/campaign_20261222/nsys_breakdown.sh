#!/usr/bin/env bash
# S3 per-iteration time breakdown (sort / S kernel / reduce / assignment) from Nsight Systems.
# Usage: CUDA_VISIBLE_DEVICES=N ./nsys_breakdown.sh
set -u
cd /home_nfs/yclai/kkm_20261222
NSYS=/home_nfs/twchou/nsys/nsight_systems-linux-x86_64-2025.6.3.343-archive/target-linux-x64/nsys
export TMPDIR=/home_nfs/yclai/tmp
OUT=results/nsys_s3_breakdown; mkdir -p $OUT
echo "# $(date -Is) $(hostname -f) GPU $CUDA_VISIBLE_DEVICES load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/# /'
run() {  # name, kkm args...
  local name=$1; shift
  echo "=== $name: $*"
  $NSYS profile -t cuda --sample=none --cpuctxsw=none --force-overwrite true -o $OUT/$name \
    ./bin/kkm --strategy s3 --budget-gb 48 "$@" --json $OUT/$name.json > $OUT/$name.log 2>&1 || echo "FAILED $name"
  $NSYS stats -r cuda_gpu_kern_sum --format csv -o $OUT/$name $OUT/$name.nsys-rep > /dev/null 2>&1
  $NSYS stats -r cuda_gpu_trace --format csv -o $OUT/$name $OUT/$name.nsys-rep > /dev/null 2>&1
  ls $OUT/$name* | sed 's/^/   /'
}
run n40k_d50_k10   --synthetic 40000 50 --k 10
run n40k_d50_k100  --synthetic 40000 50 --k 100
run n40k_d1024_k10 --synthetic 40000 1024 --k 10
run n10k_d50_k10   --synthetic 10000 50 --k 10
run acoustic_k10   --input data/acoustic.kkm1 --k 10
run letter_k10     --input data/letter.kkm1 --k 10
echo "=== done $(date +%T)"
