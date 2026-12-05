#!/usr/bin/env bash
# compute-sanitizer (memcheck, racecheck, synccheck, initcheck) on small S3
# cases: n = 2100, k in {10, 300}, d in {20, 21} (float4 and scalar loads),
# for the given variant with auto P and with P forced to 3.
#
#   scripts/sanitize_s3.sh [variant] [outdir]       (default: 3, results/sanitizer)
#   scripts/gpu7.sh scripts/sanitize_s3.sh 3
#
# Prints one line per run and exits non-zero if any run reports an error.
# Does not work under WSL unless the Windows debugger interface is enabled.
set -u
cd "$(dirname "$0")/.."
V=${1:-3}
OUT=${2:-results/sanitizer}
CS=$(command -v compute-sanitizer || echo /usr/local/cuda-12.4/bin/compute-sanitizer)
mkdir -p "$OUT"
fail=0
for tool in memcheck racecheck synccheck initcheck; do
  for k in 10 300; do
    for d in 20 21; do
      for P in 0 3; do
        f=$OUT/v${V}_${tool}_k${k}_d${d}_P${P}.txt
        "$CS" --tool "$tool" --error-exitcode 9 ./bin/kkm --strategy s3 --s3-variant "$V" \
          --s3-split "$P" --synthetic 2100 "$d" --k "$k" --iters 2 > "$f" 2>&1
        rc=$?
        [ $rc -ne 0 ] && fail=1
        echo "v$V $tool k=$k d=$d P=$P exit=$rc" \
          "$(grep -h 'ERROR SUMMARY\|RACECHECK SUMMARY' "$f" | tr -s ' ')"
      done
    done
  done
done
exit $fail
