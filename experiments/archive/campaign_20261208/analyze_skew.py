#!/usr/bin/env python3
"""Skewed initial labels: frozen-label S time vs skew; free-running dynamics."""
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
        if "meta" in r and r.get("status") == "ok":
            out.append(r)
    return out

def strat(r):
    v = r["meta"]["params"].get("s3_variant")
    return r["strategy"] + (f"v{v}" if v is not None else "")

def frac(sizes):
    n = sum(sizes)
    return max(sizes) / n if n else 0

frozen = load(sys.argv[1])
g = defaultdict(list)
for r in frozen:
    g[(strat(r), r["k"], r["init_skew"])].append(r)
contended = sum(r["meta"].get("contended", False) for r in frozen)
print(f"## frozen labels ({len(frozen)} ok runs, {contended} contended)")
print(f"{'strategy':9}{'k':>5}{'skew':>6}{'largest':>9}{'nonempty':>9}{'s_ms med':>10}{'rel to s=0':>11}{'rep spread%':>12}")
base = {}
for kk in sorted(g, key=lambda x: (x[0], x[1], x[2])):
    rs = g[kk]
    meds = [st.median(r["s_ms"][1:]) for r in rs]
    m = st.median(meds)
    if kk[2] == 0:
        base[kk[:2]] = m
    sz = rs[0]["cluster_sizes"][0]
    rel = m / base[kk[:2]] if kk[:2] in base else float("nan")
    print(f"{kk[0]:9}{kk[1]:>5}{kk[2]:>6g}{100*frac(sz):>8.1f}%{sum(1 for c in sz if c):>9}{m:>10.3f}{rel:>11.3f}"
          f"{100*(max(meds)-min(meds))/min(meds):>12.1f}")

if len(sys.argv) > 2:
    free = load(sys.argv[2])
    g = defaultdict(list)
    for r in free:
        g[(strat(r), r["k"], r["init_skew"])].append(r)
    print(f"\n## free-running ({len(free)} ok runs)")
    print(f"{'strategy':9}{'k':>5}{'skew':>6}{'largest it1':>12}{'it2':>7}{'it30':>7}{'final':>7}{'nonempty 1/2/30':>17}"
          f"{'s_ms it1':>10}{'s_ms med':>10}{'objective':>14}")
    for kk in sorted(g, key=lambda x: (x[0], x[1], x[2])):
        r = g[kk][0]
        cs = r["cluster_sizes"]
        ne = lambda s: sum(1 for c in s if c)
        s1 = st.median(x["s_ms"][0] for x in g[kk])
        sm = st.median(st.median(x["s_ms"][1:]) for x in g[kk])
        print(f"{kk[0]:9}{kk[1]:>5}{kk[2]:>6g}{100*frac(cs[0]):>11.1f}%{100*frac(cs[1]):>6.1f}%"
              f"{100*frac(cs[-1]):>6.1f}%{100*frac(r['final_sizes']):>6.1f}%"
              f"{f'{ne(cs[0])}/{ne(cs[1])}/{ne(cs[-1])}':>17}{s1:>10.3f}{sm:>10.3f}{r['objective'][-1]:>14.6g}")
    # trajectory of the largest cluster share, s3 k=10 and k=100
    for kk in sorted(g):
        if kk[0] == "s3" and kk[2] > 0:
            cs = g[kk][0]["cluster_sizes"]
            print(f"  s3 k={kk[1]} skew={kk[2]:g} largest share per iteration: "
                  + " ".join(f"{100*frac(s):.0f}" for s in cs))
