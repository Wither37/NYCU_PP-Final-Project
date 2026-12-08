#!/usr/bin/env bash
# 2026-12-08 campaign: runs 2 (Popcorn 10 reps) and 3 (S3 v0) on one GPU,
# then run 4 (OpenMP scaling, CPU only, three variants).
set -u
P=/home_nfs/yclai/NYCU_PP-Final-Project
L=/home/yclai/kkm_20261208
cd $P
export TMPDIR=/home/yclai/kkm_20261208/tmp
export KKM_GIT="b005b31-dirty (diff 24c35f12: sweep.py clock probe + 2026-12-07 working tree)"
export SWEEP_ARGS="--kkm $L/bin/kkm --out $L/results"
export MIN_FREE_GIB=46
echo "### GPU phase $(date -Is)"
scripts/run_sweeps.sh /home/yclai/kkm_20261208/popcorn10_vs_d.json /home/yclai/kkm_20261208/popcorn10_vs_n.json \
  /home/yclai/kkm_20261208/popcorn10_datasets.json /home/yclai/kkm_20261208/popcorn10_datasets_s3.json \
  /home/yclai/kkm_20261208/a6000_v0.json /home/yclai/kkm_20261208/a6000_v0_k1000.json
echo "### GPU phase rc=$? $(date -Is)"

# CPU phase: wait (up to 90 min) for host load < 32, record it either way.
for i in $(seq 1 9); do
  read l1 l5 _ < /proc/loadavg
  awk -v a=$l1 -v b=$l5 'BEGIN{exit !(a<32 && b<32)}' && break
  echo "# $(date +%T) host load $l1 $l5, waiting"; sleep 600
done
echo "### CPU phase $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
unset CUDA_VISIBLE_DEVICES
python3 scripts/sweep.py /home/yclai/kkm_20261208/cpu_threads_default.json --kkm $L/bin/kkm --out $L/results --settle-s 3
OMP_PROC_BIND=close OMP_PLACES=cores \
  python3 scripts/sweep.py /home/yclai/kkm_20261208/cpu_threads_close.json --kkm $L/bin/kkm --out $L/results --settle-s 3
python3 scripts/sweep.py /home/yclai/kkm_20261208/cpu_threads_interleave.json --kkm $L/kkm_interleave --out $L/results --settle-s 3
echo "### done $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
