#!/usr/bin/env bash
# Download the libSVM versions of the Popcorn datasets and convert them to
# kkm's KKM1 binary format (n x d float32), which loads much faster than text.
#
#   tools/fetch_datasets.sh [raw_dir] [out_dir]   (default: ~/datasets_raw, data/)
#
# Uses the *scaled* versions where libSVM has them: the polynomial kernel
# (x.y + 1)^2 squares dot products, and raw MNIST pixels (0..255) would give
# values near 1e14, far outside what fp32 accumulates accurately.
#
#   letter.scale        15,000 x 16   (Popcorn reports d = 26 for Letter)
#   acoustic_scale      78,823 x 50   (SensIT Vehicle, acoustic features)
#   mnist.scale         60,000 x 780
#   cifar10             50,000 x 3072 (libSVM page lists it; returned 404 on
#                                      2026-12-06, so it may fail)
#
# Raw downloads stay outside the repo; only the .kkm1 files go to out_dir.
# On gpu7 the datasets live on the NFS, /home_nfs/yclai/NYCU_PP-Final-Project/data
# (gpu7's /home is nearly full); scripts/gpu7.sh does not sync data/ and links
# the run directory's data/ there. Copy new .kkm1 files to that NFS folder.
set -u
cd "$(dirname "$0")/.."
RAW=${1:-$HOME/datasets_raw}
OUT=${2:-data}
B=https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass
mkdir -p "$RAW" "$OUT"
[ -x bin/kkm ] || make -s || exit 1

fetch() {  # url file
  [ -f "$RAW/$2" ] || curl -fsSL -A "kkm-course-project" -o "$RAW/$2" "$1" || {
    echo "download failed: $1" >&2; rm -f "$RAW/$2"; return 1; }
}
convert() {  # raw-file name
  local src=$RAW/$1
  case "$src" in *.bz2) [ -f "${src%.bz2}" ] || bunzip2 -k "$src"; src=${src%.bz2};; esac
  ./bin/kkm --libsvm "$src" --save-data "$OUT/$2.kkm1"
}

fetch "$B/letter.scale" letter.scale && convert letter.scale letter
fetch "$B/vehicle/acoustic_scale.bz2" acoustic_scale.bz2 && convert acoustic_scale.bz2 acoustic
fetch "$B/mnist.scale.bz2" mnist.scale.bz2 && convert mnist.scale.bz2 mnist
fetch "$B/cifar10.bz2" cifar10.bz2 && convert cifar10.bz2 cifar10
ls -la "$OUT"
