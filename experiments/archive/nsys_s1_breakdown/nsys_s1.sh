#!/usr/bin/env bash
# S1 accum_rows / accum_cols vs in-memory S kernel, Nsight Systems, one idle GPU.
set -u
cd /home_nfs/yclai/kkm_20261222
NSYS=/home_nfs/twchou/nsys/nsight_systems-linux-x86_64-2025.6.3.343-archive/target-linux-x64/nsys
export TMPDIR=/home_nfs/yclai/tmp
OUT=results/nsys_s1_breakdown; mkdir -p $OUT
smi() { nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits "$@"; }
GPU=$(smi | awk -F', ' '$2<10 && $3<100 {print $1; exit}')
[ -n "$GPU" ] || { echo "no idle GPU"; smi; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU
echo "# $(date -Is) $(hostname -f) GPU $GPU; bin $(sha1sum bin/kkm)"
smi | sed 's/^/# /'
for s in s1 inmem; do for k in 10 50; do
  name=${s}_n40k_d50_k$k
  echo "=== $name before: $(smi -i $GPU) load $(cut -d' ' -f1-3 /proc/loadavg)"
  $NSYS profile -t cuda --sample=none --cpuctxsw=none --force-overwrite true -o $OUT/$name \
    ./bin/kkm --strategy $s --budget-gb 48 --synthetic 40000 50 --k $k --json $OUT/$name.json \
    > $OUT/$name.log 2>&1 || echo "FAILED $name"
  echo "    after: $(smi -i $GPU)"
done; done
for f in $OUT/*.nsys-rep; do
  $NSYS stats -r cuda_gpu_trace,cuda_gpu_kern_sum --format csv --force-overwrite true -o ${f%.nsys-rep} $f >/dev/null 2>&1 &
done; wait
echo "=== done $(date +%T)"; ls -la $OUT
