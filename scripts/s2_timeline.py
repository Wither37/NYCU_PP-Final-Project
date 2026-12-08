#!/usr/bin/env python3
"""S2 copy/compute overlap from an Nsight Systems GPU trace.

Input: the CSV of `nsys stats --report cuda_gpu_trace --format csv` for a
`kkm --strategy s2` run. Each iteration's S phase is cut out of the trace
(from the end of the previous assignment's argmin kernel to the start of this
one) and measured as interval unions on the GPU timeline:

  copy busy    time the H2D engine moves tiles (pinned -> device)
  kernel busy  time at least one accum_rows / accum_cols kernel runs
  overlap      time both happen at once
  hidden       overlap / kernel busy: share of the S kernels hidden under copies
  link         copy bytes / copy busy, GB/s (decimal)

  python3 scripts/s2_timeline.py results/pc/nsys/s2_n40k_nbuf3_cuda_gpu_trace.csv
  uv run --with matplotlib scripts/s2_timeline.py TRACE.csv --plot out.pdf [--iter 2]

Stdlib only, except --plot (matplotlib).
"""
from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass


@dataclass
class Ev:
    start: int  # ns
    end: int
    kind: str   # "h2d", "accum", "argmin", "other"
    stream: str
    mb: float


def load(path: str) -> list[Ev]:
    evs = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            s = int(r["Start (ns)"])
            e = s + int(r["Duration (ns)"])
            name = r["Name"]
            if "Host-to-Device" in name and r["SrcMemKd"] == "Pinned":
                kind = "h2d"
            elif "accum_rows" in name or "accum_cols" in name:
                kind = "accum"
            elif "argmin_kernel" in name:
                kind = "argmin"
            else:
                kind = "other"
            mb = float(r["Bytes (MB)"]) if r.get("Bytes (MB)") else 0.0
            evs.append(Ev(s, e, kind, r["Strm"], mb))
    evs.sort(key=lambda v: v.start)
    return evs


def union(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def length(iv: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in iv)


def iterations(evs: list[Ev]) -> list[list[Ev]]:
    """S-phase events of each iteration, split at the argmin kernels."""
    argmins = [v for v in evs if v.kind == "argmin"]
    out, prev = [], 0
    for a in argmins:
        out.append([v for v in evs if v.kind in ("h2d", "accum")
                    and v.start >= prev and v.end <= a.start])
        prev = a.end
    return out


def measure(it: list[Ev]) -> dict:
    cp = union([(v.start, v.end) for v in it if v.kind == "h2d"])
    kn = union([(v.start, v.end) for v in it if v.kind == "accum"])
    both = union(cp + kn)
    c, k, u = length(cp), length(kn), length(both)
    span = max(v.end for v in it) - min(v.start for v in it)
    mb = sum(v.mb for v in it if v.kind == "h2d")
    return {
        "span_ms": span / 1e6, "copy_ms": c / 1e6, "kernel_ms": k / 1e6,
        "overlap_ms": (c + k - u) / 1e6, "hidden": (c + k - u) / k if k else 0.0,
        "copy_share": c / span if span else 0.0,
        "link_gbs": mb * 1e6 / c if c else 0.0,  # bytes / ns = GB/s
        "copies": sum(1 for v in it if v.kind == "h2d"),
    }


def plot(it: list[Ev], out: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = min(v.start for v in it)
    streams = sorted({v.stream for v in it}, key=int)
    fig, ax = plt.subplots(figsize=(7.0, 1.2 + 0.5 * len(streams)))
    colors = {"h2d": "#4C78A8", "accum": "#F58518"}
    for row, s in enumerate(streams):
        for kind in ("h2d", "accum"):
            bars = [((v.start - t0) / 1e6, (v.end - v.start) / 1e6)
                    for v in it if v.stream == s and v.kind == kind]
            off = -0.2 if kind == "h2d" else 0.2
            ax.broken_barh(bars, (row + off - 0.18, 0.36), color=colors[kind])
    ax.set_yticks(range(len(streams)), [f"stream {i}" for i in range(len(streams))])
    ax.set_ylim(len(streams) - 0.5, -0.5)
    ax.set_xlabel("time within one iteration's S phase (ms)")
    ax.set_title(title, fontsize=9, loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors["h2d"], label="H2D tile copy"),
                       Patch(color=colors["accum"], label="accum kernels")],
              loc="upper right", bbox_to_anchor=(1.0, -0.32), ncol=2,
              frameon=False, fontsize=8)  # below the axis, clear of the title
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="+", help="cuda_gpu_trace CSV(s)")
    ap.add_argument("--plot", help="write a timeline of one iteration (first trace)")
    ap.add_argument("--iter", type=int, default=2, help="iteration to plot (1-based)")
    ap.add_argument("--title", default="S2, one iteration", help="plot title")
    args = ap.parse_args()

    for path in args.trace:
        its = iterations(load(path))
        rows = [measure(it) for it in its if it]
        print(f"{path}: {len(rows)} iterations")
        keys = ["span_ms", "copy_ms", "kernel_ms", "overlap_ms", "hidden",
                "copy_share", "link_gbs"]
        print("  iter " + " ".join(f"{k:>10}" for k in keys))
        for i, r in enumerate(rows, 1):
            print(f"  {i:4d} " + " ".join(f"{r[k]:10.3f}" for k in keys))
        later = rows[1:] or rows
        print("  med  " + " ".join(f"{statistics.median(r[k] for r in later):10.3f}"
                                   for k in keys) + "   (iterations 2..N)")
    if args.plot:
        its = [it for it in iterations(load(args.trace[0])) if it]
        plot(its[args.iter - 1], args.plot, args.title)


if __name__ == "__main__":
    main()
