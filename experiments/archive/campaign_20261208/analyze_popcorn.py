#!/usr/bin/env python3
"""Popcorn 10-rep campaign: per config median/min of iter_ms_mean for popcorn,
inmem, s3; Popcorn's rep spread and what it correlates with."""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

def load(d):
    out = []
    for p in sorted(Path(d).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        if "meta" in r:
            out.append(r)
    return out

def itm(r):
    return r["iter_ms_mean"] if "iter_ms_mean" in r else st.mean(r["iter_ms"])

def key(r):
    m = r["meta"]["params"]
    inp = Path(m["input"]).stem if "input" in m else ""
    return (inp, r.get("n"), r.get("d"), r.get("k"))

for d in sys.argv[1:]:
    runs = load(d)
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r.get("status") != "ok":
            continue
        g[key(r)][r["strategy"]].append(r)
    print(f"\n## {d}  ({len(runs)} reports)")
    print(f"{'config':28}{'strat':>8}{'reps':>5}{'median':>9}{'min':>9}{'max':>9}{'spread%':>8}  modes / s_ms_med median")
    for kk in sorted(g, key=lambda x: (x[0], x[1] or 0, x[2] or 0, x[3] or 0)):
        lab = f"{kk[0] or ''} n={kk[1]} d={kk[2]} k={kk[3]}"
        for s in ("popcorn", "inmem", "s3"):
            rs = g[kk].get(s)
            if not rs:
                continue
            v = sorted(itm(x) for x in rs)
            med, lo, hi = st.median(v), v[0], v[-1]
            extra = ""
            if s == "popcorn":
                # split into modes at the largest gap if it exceeds 15% of the min
                gaps = [(v[i + 1] - v[i], i) for i in range(len(v) - 1)]
                gmax, gi = max(gaps) if gaps else (0, 0)
                if gmax > 0.15 * lo:
                    fast, slow = v[:gi + 1], v[gi + 1:]
                    extra = f"bimodal: {len(fast)} @ {st.median(fast):.2f}, {len(slow)} @ {st.median(slow):.2f}"
                else:
                    extra = "unimodal"
            else:
                sm = [x["s_ms"] for x in rs if "s_ms" in x]
                if sm:
                    extra = f"s_ms_med {st.median(st.median(a[1:]) for a in sm):.3f}"
            print(f"{lab:28}{s:>8}{len(v):>5}{med:>9.3f}{lo:>9.3f}{hi:>9.3f}{100*(hi-lo)/lo:>8.1f}  {extra}")
    # Popcorn: correlates of slowness
    pop = [r for r in runs if r.get("strategy") == "popcorn" and r.get("status") == "ok"]
    if not pop:
        continue
    rows = []
    for kk in g:
        rs = g[kk].get("popcorn", [])
        if len(rs) < 3:
            continue
        lo = min(itm(x) for x in rs)
        for x in rs:
            gb = x["meta"].get("gpu_before") or {}
            rows.append((itm(x) / lo, x["meta"]["rep"], gb.get("sm_clock_mhz"),
                         gb.get("pstate"), gb.get("temp_c"), x["meta"]["host_load_before"][0],
                         x.get("setup_ms"), x.get("run_ms"), x["meta"]["started_utc"], kk))
    slow = [r for r in rows if r[0] > 1.15]
    fast = [r for r in rows if r[0] <= 1.15]
    print(f"Popcorn runs > 15% above their config's min: {len(slow)}/{len(rows)}")
    def summ(rs, i):
        vals = [r[i] for r in rs if isinstance(r[i], (int, float))]
        return f"{st.median(vals):.1f}" if vals else "-"
    for name, i in (("rep index", 1), ("SM clock before (MHz)", 2), ("temp before", 4), ("host load", 5)):
        print(f"  {name:24} slow median {summ(slow, i):>8}   fast median {summ(fast, i):>8}")
    ps = defaultdict(lambda: [0, 0])
    for r in rows:
        ps[r[3]][r[0] > 1.15] += 1
    print("  pstate before: " + ", ".join(f"{p}: {a} fast / {b} slow" for p, (a, b) in sorted(ps.items(), key=str)))
    byrep = defaultdict(list)
    for r in rows:
        byrep[r[1]].append(r[0] > 1.15)
    print("  slow fraction by rep: " + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in sorted(byrep.items())))
