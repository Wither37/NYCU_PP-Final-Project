#!/usr/bin/env bash
# Rerun the contended padding-check runs on a pinned idle GPU.
set -u
cd ~/NYCU_PP-Final-Project
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp KKM_GIT=a3d8b1b
export CUDA_VISIBLE_DEVICES=${1:-7}
u=$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=utilization.gpu --format=csv,noheader,nounits)
echo "# $(date -Is) phase1b on GPU $CUDA_VISIBLE_DEVICES util $u load $(cut -d' ' -f1-3 /proc/loadavg)"
[ "$u" -lt 10 ] || { echo "GPU busy"; exit 3; }
SWEEP_ARGS="--rerun-contended" scripts/run_sweeps.sh experiments/a6000_v3pad.json 2>&1 | grep -v '^\[' 
python3 - <<'PY'
import json,glob
c=[f for f in glob.glob('results/a6000_v3pad/*.json') if json.load(open(f))['meta'].get('contended')]
print('still contended:',len(c))
PY
echo "=== phase1b done $(date +%T)"
