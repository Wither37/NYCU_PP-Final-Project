#!/usr/bin/env python3
"""Markdown table of S times from a directory of kkm --json reports.

    python3 scripts/results_table.py results/a6000_v3_cliff [--k 10]

Groups reports by (n, d, strategy[, s3 variant]) and prints, per group, the
median over repetitions of the per-run median S time (iterations 2..N, ms).
Reports flagged contended by sweep.py (meta.contended), or whose sibling .log
records a pre-run GPU utilization >= 10%, are counted as contended and left out; the footer says how many were dropped.
Over-budget runs show as "over budget".
"""
import argparse, glob, json, os, re, statistics as st


def label(j):
    s = j["strategy"]
    return f"s3v{j['s3_variant']}" if s == "s3" else s


def contended(path, j):
    if j.get("meta", {}).get("contended"):  # written by scripts/sweep.py
        return True
    log = path[:-5] + ".log"
    if not os.path.exists(log):
        return False
    m = re.search(r"pre=(\d+),", open(log).read())
    return bool(m) and int(m.group(1)) >= 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()

    runs, over, dropped = {}, set(), 0
    for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        j = json.load(open(f))
        if a.k is not None and j["k"] != a.k:
            continue
        key = (j["n"], j["d"])
        if j["status"] == "over_budget":
            over.add((key, label(j)))
            continue
        if j["status"] != "ok":
            continue
        if contended(f, j):
            dropped += 1
            continue
        runs.setdefault(key, {}).setdefault(label(j), []).append(
            (st.median(j["s_ms"][1:]), j["setup_ms"]))

    cols = sorted({c for v in runs.values() for c in v} | {c for _, c in over},
                  key=lambda c: ["inmem", "s1", "s2", "s3v0", "s3v1", "s3v2", "s3v3"].index(c))
    print("| n | d | " + " | ".join(cols) + " | reps | s3v2 TFLOP/s |")
    print("|---" * (len(cols) + 4) + "|")
    for key in sorted(set(runs) | {k for k, _ in over}):
        n, d = key
        cells, reps = [], set()
        for c in cols:
            if (key, c) in over:
                cells.append("over budget")
            elif c in runs.get(key, {}):
                v = runs[key][c]
                reps.add(len(v))
                cells.append(f"{st.median(x[0] for x in v):.1f}")
            else:
                cells.append("—")
        tf = "—"
        if "s3v2" in runs.get(key, {}):
            t = st.median(x[0] for x in runs[key]["s3v2"])
            tf = f"{2 * n * n * d / (t * 1e-3) / 1e12:.1f}"
        r = "/".join(str(x) for x in sorted(reps)) or "—"
        print(f"| {n} | {d} | " + " | ".join(cells) + f" | {r} | {tf} |")
    print(f"\nContended runs dropped: {dropped}.")
    if any("s2" in v for v in runs.values()):
        print("\nS2 setup (build K + fill pinned host buffer), median ms:")
        for key in sorted(runs):
            if "s2" in runs[key]:
                v = [x[1] for x in runs[key]["s2"]]
                print(f"- n={key[0]}, d={key[1]}: {st.median(v):.0f} "
                      f"(min {min(v):.0f}, max {max(v):.0f})")


if __name__ == "__main__":
    main()
