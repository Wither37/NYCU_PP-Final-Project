#!/usr/bin/env bash
# Phase 7 (2026-12-07): CPU baseline on the datasets again, only on a quiet host
# (the first attempt ran at host load 102-135 on 128 threads: kept in
# results/datasets_cpu_hostload_20261207, not a measurement).
set -u
cd /home_nfs/yclai/NYCU_PP-Final-Project
unset LD_LIBRARY_PATH
export PATH=/usr/local/cuda-12.4/bin:$PATH TMPDIR=/home_nfs/yclai/tmp
export KKM_GIT="e018546-dirty (diff a5341cbb: uncommitted docs, popcorn build.sh lib64 fix, datasets.sha256)"
P=$(cat results/phase6.pid); while kill -0 "$P" 2>/dev/null; do sleep 60; done
echo "##### phase7 start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
ok=0
for try in $(seq 1 144); do
  read l1 l5 _ < /proc/loadavg
  if awk -v a=$l1 -v b=$l5 'BEGIN{exit !(a < 32 && b < 32)}'; then ok=1; break; fi
  echo "# $(date +%T) host load $l1 $l5, waiting"; sleep 600
done
[ $ok = 1 ] || { echo "host never quiet for 24 h; CPU baseline not run"; exit 3; }
echo "# host quiet: load $(cut -d' ' -f1-3 /proc/loadavg)"
MIN_FREE_GIB=1 scripts/run_sweeps.sh experiments/datasets_cpu.json 2>&1 | grep -vE ': ok \('
echo "##### phase7 done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
