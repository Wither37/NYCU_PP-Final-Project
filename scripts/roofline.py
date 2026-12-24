#!/usr/bin/env python3
"""Roofline of the four strategies from kkm JSON reports and a byte model.

    python3 scripts/roofline.py results/vs_d results/vs_n -o plots/roofline.pdf
    python3 scripts/roofline.py results/vs_d --table      # numbers only, no plot

Each point is one configuration (median over repetitions of each run's median
S time, iterations 2..N; contended runs dropped). Its y value is the attained
rate; its x value is the arithmetic intensity against the memory level the
data has to come from, both from the model below (ncu counters are not
available on gpu7; the S3 byte model was checked against counters on the
4070 Ti, see experiments/RESULTS.md):

  S3 (v3 reports only: they carry the working set):   flops = 2 n^2 d
    fits (s3_ws_bytes <= s3_ws_target_bytes): DRAM bytes = 4 n d (1 + W),
        the row tiles once plus one column sweep per wave,
        W = ceil(ceil(n/128) * P / slots); a lower bound.
    no fit: DRAM bytes = ceil(n/128)^2 * 128 * d * 4, each row tile re-read
        once per column tile.
  In-memory: flops = n^2 (one add per K entry), bytes 4 n^2 from DRAM.
  S1:        flops = n^2, bytes 4 n^2 from DRAM: the stored triangle is read
        twice per iteration, by rows and by mirrored columns (ncu on the
        4070 Ti measured the same, experiments/RESULTS.md 2026-12-22).
  S2:        flops = n^2, bytes = the upper-triangular tiles actually copied
        over PCIe, diagonal tiles whole: 2 (n^2 + sum of squared tile sizes),
        1.10 x 2 n^2 at n = 40k (plotted against the PCIe roof).

Roofs default to the measured gpu7 A6000 values (experiments/RESULTS.md,
"A6000 roofs"): FMA 33.77 TFLOP/s, DRAM read 713 GB/s, L2 2.2 TB/s, PCIe
26.25 GB/s. Override them with --fma/--dram/--l2/--pcie for another GPU.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict


def reports(paths):
    for p in paths:
        files = sorted(glob.glob(os.path.join(p, "*.json"))) if os.path.isdir(p) else [p]
        for f in files:
            try:
                j = json.load(open(f, encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if j.get("status") != "ok" or j.get("meta", {}).get("contended"):
                continue
            if len(j.get("s_ms") or []) < 2:
                continue
            yield j


def model(j):
    """(series, flops, bytes, level) for one report, or None if not modelled."""
    n, d, s = j["n"], j["d"], j["strategy"]
    if s == "s3":
        if "s3_ws_bytes" not in j:
            return None  # v0..v2: no working-set record
        flops = 2.0 * n * n * d
        rows = math.ceil(n / 128)
        if j["s3_ws_bytes"] <= j["s3_ws_target_bytes"]:
            waves = math.ceil(rows * j["s3_split"] / j["s3_slots"])
            return "s3", flops, 4.0 * n * d * (1 + waves), "dram"
        return "s3", flops, rows * rows * 128.0 * d * 4, "dram"
    if s == "inmem":
        return s, float(n) * n, 4.0 * n * n, "dram"
    if s == "s1":
        return s, float(n) * n, 4.0 * n * n, "dram"
    if s == "s2":
        t = j["tile"]
        diag = sum(min(t, n - i) ** 2 for i in range(0, n, t))
        return s, float(n) * n, 2.0 * (n * n + diag), "pcie"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="result directories or report files")
    ap.add_argument("-o", "--out", help="figure file (.pdf/.png)")
    ap.add_argument("--table", action="store_true", help="print the points")
    ap.add_argument("--fma", type=float, default=33.77, help="TFLOP/s")
    ap.add_argument("--dram", type=float, default=713.0, help="GB/s")
    ap.add_argument("--l2", type=float, default=2200.0, help="GB/s")
    ap.add_argument("--pcie", type=float, default=26.25, help="GB/s")
    ap.add_argument("--title", default="RTX A6000 (gpu7)")
    args = ap.parse_args()

    groups = defaultdict(list)
    for j in reports(args.paths):
        m = model(j)
        if m is None:
            continue
        series, flops, nbytes, level = m
        key = (series, j["n"], j["d"], j["k"], level)
        groups[key].append((statistics.median(j["s_ms"][1:]), flops, nbytes))
    if not groups:
        sys.exit("no modelled ok runs found")

    pts = []
    for (series, n, d, k, level), v in sorted(groups.items()):
        ms = statistics.median(x[0] for x in v)
        flops, nbytes = v[0][1], v[0][2]
        pts.append(dict(series=series, n=n, d=d, k=k, level=level, ms=ms,
                        ai=flops / nbytes, tflops=flops / (ms * 1e-3) / 1e12,
                        gbs=nbytes / (ms * 1e-3) / 1e9))
    if args.table or not args.out:
        print("series  n       d     k    level  S_ms       AI(flop/B)  TFLOP/s  GB/s(model)")
        for p in pts:
            print(f"{p['series']:6s}  {p['n']:6d}  {p['d']:4d}  {p['k']:3d}  {p['level']:5s}"
                  f"  {p['ms']:9.3f}  {p['ai']:10.2f}  {p['tflops']:7.3f}  {p['gbs']:8.1f}")
    if not args.out:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plot import SERIES_STYLE, SURFACE, TEXT, TEXT_2, GRID  # noqa: E402

    fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xs = [10 ** (e / 20) for e in range(-30, 101)]  # 0.03 .. 1e5 flop/B
    fma = args.fma
    for bw, label, style in ((args.dram, f"DRAM {args.dram:.0f} GB/s", "-"),
                             (args.l2, f"L2 {args.l2 / 1000:.1f} TB/s", "--"),
                             (args.pcie, f"PCIe {args.pcie:.2f} GB/s", ":")):
        ys = [min(fma, x * bw / 1000) for x in xs]
        ax.plot(xs, ys, style, color=TEXT_2, lw=1)
        x_lab = 0.06 if bw < 100 else 0.4
        ax.text(x_lab, x_lab * bw / 1000 * 1.25, label, color=TEXT_2, fontsize=7,
                rotation=0, va="bottom")
    ax.axhline(fma, color=TEXT_2, lw=1)
    ax.text(xs[-1], fma * 1.08, f"FP32 FMA {fma:.1f} TFLOP/s", color=TEXT_2,
            fontsize=7, ha="right")
    for series in ("inmem", "s1", "s2", "s3"):
        sp = [p for p in pts if p["series"] == series]
        if not sp:
            continue
        label, color, marker = SERIES_STYLE[series]
        ax.scatter([p["ai"] for p in sp], [p["tflops"] for p in sp], s=18, color=color,
                   marker=marker, label=label, zorder=3, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (flop / byte, model)", color=TEXT)
    ax.set_ylabel("attained TFLOP/s", color=TEXT)
    ax.set_title(args.title, color=TEXT, fontsize=10)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out} ({len(pts)} points)")


if __name__ == "__main__":
    main()
