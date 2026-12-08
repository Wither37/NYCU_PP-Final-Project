#!/bin/sh
# bin/kkm under numactl --interleave=all, for the OpenMP NUMA sweep:
#   python3 scripts/sweep.py experiments/cpu_threads_interleave.json --kkm scripts/kkm_interleave.sh
exec numactl --interleave=all "$(dirname "$0")/../bin/kkm" "$@"
