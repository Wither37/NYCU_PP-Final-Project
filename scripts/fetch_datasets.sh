#!/usr/bin/env bash
# Download the real datasets of the evaluation (proposal Sec. 6.4: the libSVM
# sets Popcorn uses) and convert them to KKM1 binaries for `kkm --input`.
#
#   scripts/fetch_datasets.sh                   # all four -> data/<name>.kkm1
#   scripts/fetch_datasets.sh acoustic letter   # only these
#
# Needs curl, bunzip2, awk, sha256sum and a built bin/kkm (conversion only,
# no GPU). Downloads go to data/raw/, which, like data/, is git-ignored.
#
# Environment:
#   DATA_DIR=data        where the .kkm1 files (and raw/) go
#   KKM=bin/kkm          the binary used for the conversion
#   LIBSVM_BASE=...      mirror of .../libsvmtools/datasets/multiclass; if the
#                        main site fails, a web.archive.org copy is tried
#   FORCE=1              convert again even if data/<name>.kkm1 exists
#
# Which files and why (see experiments/README.md, "Real datasets"):
#   training sets only, the libSVM *scaled* versions where they exist, so the
#   degree-2 polynomial kernel stays well inside fp32 range; CIFAR-10 has no
#   scaled version, so its 0..255 pixels are divided by 255 here (the
#   convention of mnist.scale). Letter is letter.scale.tr, whose n = 10,500
#   matches Popcorn's table; it has 16 features (Popcorn's table says 26,
#   which is the number of classes).
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_DIR=${DATA_DIR:-data}
KKM=${KKM:-bin/kkm}
BASE=${LIBSVM_BASE:-https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass}
ARCHIVE=https://web.archive.org/web/2025id_/https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass
SUMS=scripts/datasets.sha256

# name  file under BASE  divide values by  expected n  expected d
TABLE="
acoustic vehicle/acoustic_scale.bz2 1   78823 50
letter   letter.scale.tr            1   10500 16
mnist    mnist.scale.bz2            1   60000 780
cifar10  cifar10.bz2                255 50000 3072
"

die() { echo "fetch_datasets: $*" >&2; exit 1; }
[ -x "$KKM" ] || die "$KKM not found; build it first (make, see CLAUDE.md)"

want=("$@")
[ ${#want[@]} -gt 0 ] || want=(acoustic letter mnist cifar10)
mkdir -p "$DATA_DIR/raw"

download() {  # $1 = path under BASE, $2 = destination
  local tmp="$2.part"
  for url in "$BASE/$1" "$ARCHIVE/$1"; do
    echo "  downloading $url"
    if curl -fL --progress-bar --retry 2 --connect-timeout 20 -o "$tmp" "$url"; then
      # the archive answers some misses with an HTML page
      if head -c 512 "$tmp" | grep -qi "<html"; then
        echo "  got an HTML page, not the file"
        continue
      fi
      mv "$tmp" "$2"
      return 0
    fi
  done
  rm -f "$tmp"
  return 1
}

for name in "${want[@]}"; do
  line=$(echo "$TABLE" | awk -v n="$name" '$1 == n')
  [ -n "$line" ] || die "unknown dataset '$name' (have: acoustic letter mnist cifar10)"
  read -r _ file div exp_n exp_d <<<"$line"
  out="$DATA_DIR/$name.kkm1"
  echo "== $name"
  if [ -f "$out" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "  $out exists (FORCE=1 to redo)"
    continue
  fi

  raw="$DATA_DIR/raw/$(basename "$file")"
  [ -f "$raw" ] || download "$file" "$raw" || die "could not download $file; set LIBSVM_BASE to a mirror"

  sum=$(sha256sum "$raw" | awk '{print $1}')
  expected=$(awk -v f="$(basename "$file")" '$2 == f {print $1}' "$SUMS")
  if [ -z "$expected" ]; then
    echo "  WARNING: no recorded checksum for $(basename "$file"); after checking the file, add"
    echo "    $sum  $(basename "$file")"
    echo "  to $SUMS so everyone converts the same bytes"
  elif [ "$sum" != "$expected" ]; then
    die "checksum mismatch for $raw: got $sum, recorded $expected"
  else
    echo "  sha256 ok"
  fi

  text="$raw"
  if [[ "$raw" == *.bz2 ]]; then
    text="${raw%.bz2}"
    [ -f "$text" ] || { echo "  decompressing"; bunzip2 -kc "$raw" > "$text.part" && mv "$text.part" "$text"; }
  fi
  if [ "$div" != 1 ]; then
    echo "  dividing every value by $div"
    awk -v s="$div" '{ printf "%s", $1
                       for (i = 2; i <= NF; i++) { split($i, a, ":"); printf " %s:%.9g", a[1], a[2] / s }
                       printf "\n" }' "$text" > "$text.div$div.part"
    mv "$text.div$div.part" "$text.div$div"
    text="$text.div$div"
  fi

  echo "  converting $text"
  msg=$("$KKM" --libsvm "$text" --save-data "$out")
  echo "  $msg"
  n=$(sed -n 's/.*(n=\([0-9]*\), d=\([0-9]*\)).*/\1/p' <<<"$msg")
  d=$(sed -n 's/.*(n=\([0-9]*\), d=\([0-9]*\)).*/\2/p' <<<"$msg")
  if [ "$n" != "$exp_n" ] || [ "$d" != "$exp_d" ]; then
    echo "  WARNING: expected n=$exp_n d=$exp_d (LIBSVM page), got n=$n d=$d"
  fi
done
echo "done; use e.g.  bin/kkm --input $DATA_DIR/acoustic.kkm1 --strategy s2 --k 10"
