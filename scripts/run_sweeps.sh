#!/usr/bin/env bash
# Run several sweep specs back to back on ONE GPU, holding a small placeholder
# allocation (tools/gpu_hold.cu, 256 MiB, no compute) on that GPU for the
# whole batch, so nvidia-smi shows the card in use between the short kkm runs.
# The placeholder is released when the batch ends or is interrupted, and it
# exits by itself if this script dies.
#
#   scripts/run_sweeps.sh experiments/vs_n.json experiments/vs_d.json
#   SWEEP_ARGS="--only strategy=inmem,s1,s2" scripts/run_sweeps.sh ...
#   nohup scripts/run_sweeps.sh ... > results/batch.log 2>&1 < /dev/null &
#
# GPU choice (unless CUDA_VISIBLE_DEVICES is set): among GPUs below 10%
# utilization with at least MIN_FREE_GIB free (default 46, enough for the
# in-memory path at the 48 GB budget), the least utilized, then most free.
# Exits without running anything if no GPU qualifies. Course rule: one GPU.
set -u
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda-12.4/bin:$PATH
MIN_FREE_GIB=${MIN_FREE_GIB:-46}
HOLD_MIB=${HOLD_MIB:-256}
[ $# -gt 0 ] || { echo "usage: $0 spec.json [spec.json ...]" >&2; exit 2; }

make -s -j16 >&2 || exit 1
if [ ! -x bin/gpu_hold ] || [ tools/gpu_hold.cu -nt bin/gpu_hold ]; then
  nvcc -O2 -o bin/gpu_hold tools/gpu_hold.cu || exit 1
fi

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
        | awk -F', *' -v need=$((MIN_FREE_GIB * 1024)) '$2 < 10 && $3 >= need' \
        | sort -t, -k2,2n -k3,3nr | head -1 | cut -d, -f1 | tr -d ' ')
  if [ -z "$GPU" ]; then
    echo "# no GPU below 10% utilization with >= ${MIN_FREE_GIB} GiB free; not starting" >&2
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >&2
    exit 3
  fi
  export CUDA_VISIBLE_DEVICES=$GPU
fi

echo "# $(date -Is) host $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg)" \
     "GPU $CUDA_VISIBLE_DEVICES, specs: $*, sweep args: ${SWEEP_ARGS:-}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/# /'

./bin/gpu_hold "$HOLD_MIB" 8 &
HOLD=$!
trap 'kill $HOLD 2>/dev/null; wait $HOLD 2>/dev/null' EXIT
trap 'exit 130' INT TERM

rc=0
for spec in "$@"; do
  echo "=== $spec $(date +%T)"
  # shellcheck disable=SC2086
  python3 scripts/sweep.py "$spec" --settle-s 3 ${SWEEP_ARGS:-} || rc=1
done
echo "=== done $(date +%T)"
exit $rc
