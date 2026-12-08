#!/usr/bin/env python3
"""OpenMP scaling: iteration time, speedup, efficiency, achieved GB/s of K."""
import json, statistics as st, sys
from pathlib import Path
from collections import defaultdict
for d in sys.argv[1:]:
    g = defaultdict(list)
    for p in Path(d).glob("*.json"):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        if r.get("status") == "ok" and "meta" in r:
            g[r["threads"]].append(r)
    if not g:
        continue
    n = next(iter(g.values()))[0]["n"]
    kbytes = 4 * n * n
    t1 = st.median(st.median(r["iter_ms"][1:]) for r in g[min(g)])
    print(f"\n## {d}  (K = {kbytes/1e9:.2f} GB per iteration)")
    print(f"{'threads':>8}{'iter ms':>10}{'speedup':>9}{'eff%':>7}{'GB/s':>8}{'build s':>9}{'spread%':>9}{'load before':>13}")
    for t in sorted(g):
        meds = [st.median(r["iter_ms"][1:]) for r in g[t]]
        m = st.median(meds)
        b = st.median(r["build_ms"] for r in g[t]) / 1e3
        ld = [r["meta"]["host_load_before"][0] for r in g[t]]
        print(f"{t:>8}{m:>10.2f}{t1/m:>9.2f}{100*t1/m/t:>7.0f}{kbytes/(m/1e3)/1e9:>8.1f}{b:>9.2f}"
              f"{100*(max(meds)-min(meds))/min(meds):>9.1f}{f'{min(ld):.0f}-{max(ld):.0f}':>13}")
