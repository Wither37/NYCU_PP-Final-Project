#!/usr/bin/env python3
"""Cost model of the proposal (Sec. 6) and the strategy selector built on it.

    python3 scripts/costmodel.py limits   --machine a6000
    python3 scripts/costmodel.py predict  --machine a6000 --n 215373 --d 50 --k 100 --budget-gb 48
    python3 scripts/costmodel.py calibrate results/vs_d/runs.csv --filter n=40000 \
        --base a6000 --name a6000_measured -o experiments/a6000_measured.json
    python3 scripts/costmodel.py validate results/vs_n/runs.csv --machine a6000
    python3 scripts/costmodel.py select   results/vs_n/runs.csv --machine a6000

Time to compute S once, per strategy (bytes or flops / rate):

    inmem  4 n^2 bytes of K read from device memory               / B_gpu
    s1     the upper tiles read twice, by rows and by mirrored
           columns: exactly 4 n^2 bytes                           / B_gpu   (ours)
    s2     the upper tiles, ~2 n^2 bytes, over PCIe                / B_pcie
    s3     2 n^2 d flops of X X^T                                  / F_eff(d)
    popcorn the Popcorn baseline (baselines/popcorn/): K stored like
           inmem, one SpMV over 4 n^2 bytes per iteration          / B_popcorn
           (only when the profile has B_popcorn_GBps; calibrated on its
           iter_ms_mean, its only timing, so it includes the assignment)

The proposal's Eq. (6) is the leading-order form (--leading); by default the
byte counts are exact for the tiling in src/strategy.cu (S2 moves
2 n^2 + 2 n T bytes, ~2% more at n = 215k). Like the proposal, the model leaves
out the kernel function, the accumulation into S, synchronization, reading X,
the assignment step and the one-time construction of K, so it is a lower
bound; the measured/predicted ratio says by how much.

Memory per strategy is the sum of the allocations in src/ (driver inputs,
assignment workspace, strategy storage), so it can be checked byte for byte
against a run's device_peak. A strategy fits when it is within 0.9 x the GPU
budget and its pinned host memory within the host budget, as budget.cu
enforces. S3 variants 2/3 add P x n x k floats of partial sums when they
split (P > 1); that is modeled only for a forced --s3-split, because the auto
choice depends on the GPU (SM count, L2 size) and on the free budget.

Machine profiles live in experiments/machines.json (or any JSON file given
as path[:name]). F_eff may be one number or a table [[d, TFLOP/s], ...],
interpolated in log d, because S3's throughput depends on d.

Python 3.8+, stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

GIB = 1 << 30
GPU_HEADROOM = 0.9  # budget.cu: M_gpu = 0.9 x budget
MACHINES = Path(__file__).resolve().parent.parent / "experiments" / "machines.json"
STRATEGIES = ("inmem", "s1", "s2", "s3")
# The Popcorn baseline is modeled when the machine profile has B_popcorn_GBps.
POPCORN = "popcorn"
MODELED = STRATEGIES + (POPCORN,)
# Popcorn builds K with cuBLAS SYRK when n / d <= GEMM_THRESHOLD
# (src/include/common.h of the pinned commit), which needs a second n x n
# buffer (kernels.cuh:605); otherwise GEMM, in place.
POPCORN_GEMM_THRESHOLD = 100
# Popcorn's peak minus (full K + our driver inputs) over every A6000 run,
# 2026-12-07: 9-31 MiB (cuBLAS/cuSPARSE workspace, its own label/distance
# buffers). Modeled as this bound.
POPCORN_EXTRA = 32 << 20
DEFAULT_TILE, DEFAULT_NBUF, DEFAULT_S3_VARIANT = 4096, 3, 2
S3_SORT_CHUNK = 2048  # s3_fused.cu kSortChunk
STRATEGY_OPTS = ("p_tile", "p_nbuf", "p_s3_variant", "p_s3_split")


# ------------------------------------------------------------------ machine ---

class Machine:
    """Rates in SI units: B in bytes/s, F in flop/s."""

    def __init__(self, name: str, prof: dict):
        self.name = name
        self.prof = prof
        self.B_gpu = prof["B_gpu_GBps"] * 1e9
        self.B_pcie = prof["B_pcie_GBps"] * 1e9
        bp = prof.get("B_popcorn_GBps")
        self.B_popcorn = bp * 1e9 if bp else None
        f = prof["F_eff_TFLOPs"]
        self.F_table = sorted((float(d), float(t) * 1e12) for d, t in f) \
            if isinstance(f, list) else None
        self.F_scalar = None if self.F_table else float(f) * 1e12
        hb = prof.get("host_budget_GiB")
        self.host_budget = int(hb * GIB) if hb else None

    def F_eff(self, d: float) -> float:
        if self.F_scalar is not None:
            return self.F_scalar
        t = self.F_table
        if d <= t[0][0]:
            return t[0][1]
        if d >= t[-1][0]:
            return t[-1][1]
        for (d0, f0), (d1, f1) in zip(t, t[1:]):
            if d0 <= d <= d1:
                w = (math.log(d) - math.log(d0)) / (math.log(d1) - math.log(d0))
                return f0 + w * (f1 - f0)
        raise AssertionError


def load_machine(spec: str) -> Machine:
    """NAME from experiments/machines.json, or path.json[:NAME]."""
    if ".json:" in spec:
        path, name = spec.rsplit(":", 1)
    elif spec.endswith(".json"):
        path, name = spec, ""
    else:
        path, name = str(MACHINES), spec
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "B_gpu_GBps" in data:
        return Machine(name or Path(path).stem, data)
    if not name:
        if len(data) != 1:
            sys.exit(f"{path} has several profiles ({', '.join(data)}); use {path}:NAME")
        name = next(iter(data))
    if name not in data:
        sys.exit(f"no machine '{name}' in {path}; have {', '.join(data)}")
    return Machine(name, data[name])


# ------------------------------------------------------------------- memory ---

def tile_edges(n: int, T: int) -> list:
    q, r = divmod(n, T)
    return [T] * q + ([r] if r else [])


def upper_tile_elems(n: int, T: int) -> int:
    """Elements in upper_tiles(n, T): sum over I <= J of R_I x C_J."""
    sq = sum(e * e for e in tile_edges(n, T))
    return (n * n + sq) // 2


def base_device_bytes(n: int, d: int, k: int) -> int:
    """driver.cu DeviceInputs + assign.cu GpuAssign, shared by every strategy."""
    inputs = 4 * n * d + 4 * n + 2 * 4 * n + 4 * n * k  # X, diag, labels x2, S
    assign = 4 * k + 3 * 8 * k + 8 + 8 + 4              # size, 3 double[k], scalars
    return inputs + assign


def device_bytes(strategy: str, n: int, d: int, k: int, tile: int = DEFAULT_TILE,
                 nbuf: int = DEFAULT_NBUF, s3_variant: int = DEFAULT_S3_VARIANT,
                 s3_split: int = 0, leading: bool = False) -> int:
    if leading:  # proposal Table 1: storage of K only (S3: X and S)
        return {"inmem": 4 * n * n, "s1": 2 * n * n, "s2": 0,
                "s3": 4 * n * (d + k), POPCORN: 4 * n * n}[strategy]
    b = base_device_bytes(n, d, k)
    if strategy == "inmem":
        return b + 4 * n * n
    if strategy == "s1":
        return b + 4 * upper_tile_elems(n, tile)
    if strategy == "s2":
        ntiles = len(tile_edges(n, tile)) * (len(tile_edges(n, tile)) + 1) // 2
        edge = min(tile, n)
        return b + 4 * min(nbuf, ntiles) * edge * edge
    if strategy == POPCORN:
        copies = 2 if n / d <= POPCORN_GEMM_THRESHOLD else 1
        return b + copies * 4 * n * n + POPCORN_EXTRA
    if strategy == "s3":
        if s3_variant == 0:
            return b
        bn = 64 if s3_variant == 1 else 128
        nb = -(-n // S3_SORT_CHUNK)
        max_tiles = -(-n // bn) + k
        # Xp, perm, bcnt, counts + offsets, three tile lists, ntiles (workspace_bytes())
        ws = 4 * n * d + 4 * n + 4 * nb * k + 8 * k + 12 * max_tiles + 4
        part = 4 * s3_split * n * k if s3_variant >= 2 and s3_split > 1 else 0
        return b + ws + part
    raise ValueError(f"no memory model for strategy '{strategy}'")


def host_bytes(strategy: str, n: int, tile: int = DEFAULT_TILE, leading: bool = False) -> int:
    if strategy != "s2":
        return 0
    return 2 * n * n if leading else 4 * upper_tile_elems(n, tile)


def gpu_limit(budget_bytes: int) -> int:
    return int(GPU_HEADROOM * budget_bytes)  # static_cast<size_t>(0.9 * budget)


# --------------------------------------------------------------------- time ---

BOUND = {"inmem": "B_gpu", "s1": "B_gpu", "s2": "B_pcie", "s3": "F_eff",
         POPCORN: "B_popcorn"}


def modeled(m: Machine) -> tuple:
    """Strategies the profile can predict."""
    return MODELED if m.B_popcorn else STRATEGIES


def s_time_s(m: Machine, strategy: str, n: int, d: int, tile: int = DEFAULT_TILE,
             leading: bool = False) -> float:
    """Predicted time to compute S once, in seconds."""
    if strategy in ("inmem", "s1"):  # s1: 2 n^2 + 2 n T rows pass, 2 n^2 - 2 n T columns
        return 4 * n * n / m.B_gpu
    if strategy == "s2":
        return host_bytes("s2", n, tile, leading) / m.B_pcie
    if strategy == "s3":
        return 2 * n * n * d / m.F_eff(d)
    if strategy == POPCORN:
        if not m.B_popcorn:
            raise ValueError(f"machine {m.name} has no B_popcorn_GBps")
        return 4 * n * n / m.B_popcorn
    raise ValueError(f"no time model for strategy '{strategy}'")


def crossover_d(m: Machine, other: str) -> float:
    """d at which S3's time equals `other`'s (n cancels in the leading terms)."""
    # 2 n^2 d / F(d) = c n^2 / B   <=>   d / F(d) = c / (2 B)
    c, B = {"inmem": (4, m.B_gpu), "s1": (4, m.B_gpu), "s2": (2, m.B_pcie),
            POPCORN: (4, m.B_popcorn)}[other]
    if not B:
        raise ValueError(f"machine {m.name} has no rate for {other}")
    target = c / (2 * B)
    if m.F_scalar is not None:
        return target * m.F_scalar  # inmem: 2 F / B_gpu;  s2: F / B_pcie
    lo, hi = 1e-3, 1e7  # bisection; d / F(d) is increasing unless F grows faster than d
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if mid / m.F_eff(mid) < target else (lo, mid)
    return lo


# ----------------------------------------------------------------- selector ---

def choose(m: Machine, n: int, d: int, k: int, budget_bytes: int, host_budget_bytes=None,
           candidates=STRATEGIES, opts=None, leading: bool = False):
    """The selector: the fitting strategy with the least predicted S time.

    Returns (choice or None, [per-candidate dict]). opts maps a strategy to
    its keyword options (tile, nbuf, s3_variant)."""
    opts = opts or {}
    host_budget = host_budget_bytes if host_budget_bytes is not None else m.host_budget
    table = []
    for s in candidates:
        o = opts.get(s, {})
        dev = device_bytes(s, n, d, k, leading=leading, **o)
        host = host_bytes(s, n, o.get("tile", DEFAULT_TILE), leading)
        fits = dev <= gpu_limit(budget_bytes) and (host_budget is None or host <= host_budget)
        t = s_time_s(m, s, n, d, o.get("tile", DEFAULT_TILE), leading)
        table.append({"strategy": s, "device_bytes": dev, "host_bytes": host, "fits": fits,
                      "t_s": t, "bound": BOUND[s]})
    ok = [r for r in table if r["fits"]]
    return (min(ok, key=lambda r: r["t_s"])["strategy"] if ok else None), table


# -------------------------------------------------------------- runs.csv io ---

def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load_runs(path: Path, filters, keep_contended: bool = False) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for flt in filters:
        key, _, want = flt.partition("=")
        if rows and key not in rows[0]:
            sys.exit(f"--filter: no column '{key}'; columns: {', '.join(rows[0])}")
        target = num(want)
        rows = [r for r in rows
                if (num(r[key]) == target if target is not None else r[key] == want)]
    if not keep_contended:
        rows = [r for r in rows if not (r.get("contended") == "True" and r["status"] == "ok")]
    return [r for r in rows if r["status"] in ("ok", "over_budget")]


def row_opts(r: dict) -> dict:
    """Strategy options of a run (sweep parameters if set, else kkm defaults)."""
    def get(col, default):
        v = num(r.get(col))
        return int(v) if v is not None else default
    s = r["strategy"]
    if s in ("s1", "s2"):
        o = {"tile": get("p_tile", DEFAULT_TILE)}
        if s == "s2":
            o["nbuf"] = get("p_nbuf", DEFAULT_NBUF)
        return o
    if s == "s3":
        return {"s3_variant": get("p_s3_variant", DEFAULT_S3_VARIANT),
                "s3_split": get("p_s3_split", 0)}
    return {}


def ndk(r: dict):
    return int(num(r["n"])), int(num(r["d"])), int(num(r["k"]))


def predict_row_ms(m: Machine, r: dict, leading: bool = False):
    """Predicted S time (ms) of a runs.csv row, None if the model has no term."""
    if r["strategy"] not in modeled(m):
        return None
    n, d, _ = ndk(r)
    return 1e3 * s_time_s(m, r["strategy"], n, d, row_opts(r).get("tile", DEFAULT_TILE),
                          leading)


def aggregate(rows: list, metric: str):
    """(config key, strategy) -> {'ms': median over reps or None, 'status', 'row', 'peak'}.

    The config key is every p_ column except the strategy and its options."""
    groups = defaultdict(list)
    pcols = sorted({c for r in rows for c in r if c.startswith("p_")}
                   - {"p_strategy", *STRATEGY_OPTS})
    for r in rows:
        key = tuple((c, r.get(c, "")) for c in pcols)
        groups[(key, r["strategy"])].append(r)
    out = {}
    for (key, s), rs in groups.items():
        variants = {tuple(r.get(c, "") for c in STRATEGY_OPTS) for r in rs}
        if len(variants) > 1:
            sys.exit(f"{s} has several option settings in one configuration "
                     f"({', '.join(c for c in STRATEGY_OPTS if len({r.get(c, '') for r in rs}) > 1)}); "
                     "pick one with --filter")
        ok = [num(r[metric]) for r in rs if r["status"] == "ok" and num(r[metric]) is not None]
        peaks = [num(r["device_peak"]) for r in rs if r["status"] == "ok" and num(r.get("device_peak"))]
        out[(key, s)] = {"ms": statistics.median(ok) if ok else None,
                         "status": "ok" if any(r["status"] == "ok" for r in rs)
                         else "over_budget",
                         "reps": len(ok), "row": rs[0],
                         "peak": statistics.median(peaks) if peaks else None}
    return out


def aggregate_mixed(rows: list, metric: str, popcorn_metric: str):
    """aggregate(), but Popcorn rows timed by popcorn_metric: Popcorn reports
    only iter_ms_mean, so with the default s_ms_med it would have no time."""
    ours = aggregate([r for r in rows if r["strategy"] != POPCORN], metric)
    pop = [r for r in rows if r["strategy"] == POPCORN]
    if pop:
        ours.update(aggregate(pop, popcorn_metric))
    return ours


def config_label(r: dict) -> str:
    n, d, k = ndk(r)
    b = num(r.get("budget_bytes"))
    return f"n={n} d={d} k={k}" + (f" budget={b / GIB:g}G" if b else "")


# ----------------------------------------------------------------- commands ---

def fmt_bytes(b: float) -> str:
    return f"{b / GIB:.3f} GiB" if b >= GIB / 100 else f"{b / (1 << 20):.2f} MiB"


def cmd_limits(a) -> int:
    m = load_machine(a.machine)
    print(f"machine {m.name}: B_gpu {m.B_gpu / 1e9:g} GB/s, B_pcie {m.B_pcie / 1e9:g} GB/s, "
          + (f"B_popcorn {m.B_popcorn / 1e9:g} GB/s, " if m.B_popcorn else "") +
          f"F_eff(d={a.d}) {m.F_eff(a.d) / 1e12:.4g} TFLOP/s")
    host = int(a.host_budget_gb * GIB) if a.host_budget_gb else m.host_budget
    print(f"\nmax n (Table 1; leading = storage of K only, exact = every allocation at "
          f"d={a.d}, k={a.k}, host budget {fmt_bytes(host) if host else 'unset'})")
    print(f"{'strategy':10}{'budget':>8}{'leading':>14}{'exact':>14}   binding limit")
    for s in modeled(m):
        for gb in a.budgets:
            lim = gpu_limit(int(gb * GIB))
            if s == "s3":  # time-bound: n = sqrt(T x F / (2 d))
                lead = math.isqrt(int(a.time_s * m.F_eff(a.d) / (2 * a.d)))
                exact, why = lead, f"time ({a.time_s:g} s/iteration)"
            else:
                if s == "s2":
                    lead = math.isqrt(host // 2) if host else None
                    why = "host memory"
                else:
                    lead = math.isqrt(lim // (2 if s == "s1" else 4))
                    why = "GPU memory"

                def fits(n):
                    return (device_bytes(s, n, a.d, a.k) <= lim
                            and (host is None or host_bytes(s, n) <= host))
                lo, hi = 1, 1 << 24
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    lo, hi = (mid, hi) if fits(mid) else (lo, mid - 1)
                exact = lo if (s != "s2" or host) else None  # S2 has no GPU-side limit
            lead_s, exact_s = (f"{v:,}" if v else "-" for v in (lead, exact))
            print(f"{s:10}{gb:>7g}G{lead_s:>14}{exact_s:>14}   {why}")
    print("\ncrossover d (leading terms, n cancels)")
    print(f"  S3 beats in-memory when d < 2 F_eff / B_gpu = {crossover_d(m, 'inmem'):.2f}")
    print(f"  S3 beats S2        when d < F_eff / B_pcie  = {crossover_d(m, 's2'):.2f}")
    if m.B_popcorn:
        print(f"  S3 beats Popcorn   when d < 2 F_eff / B_popcorn = "
              f"{crossover_d(m, POPCORN):.2f}")
    return 0


def cmd_predict(a) -> int:
    m = load_machine(a.machine)
    host = int(a.host_budget_gb * GIB) if a.host_budget_gb else None
    opts = {"s1": {"tile": a.tile}, "s2": {"tile": a.tile, "nbuf": a.nbuf},
            "s3": {"s3_variant": a.s3_variant}}
    choice, table = choose(m, a.n, a.d, a.k, int(a.budget_gb * GIB), host, opts=opts,
                           leading=a.leading)
    print(f"machine {m.name}; n={a.n} d={a.d} k={a.k}; GPU budget {a.budget_gb:g} GiB "
          f"(limit {fmt_bytes(gpu_limit(int(a.budget_gb * GIB)))}); "
          f"{'leading-order' if a.leading else 'exact'} terms")
    print(f"{'strategy':9}{'device':>13}{'host':>13}{'fits':>6}{'S ms':>12}"
          f"{f'{a.iters} iters s':>14}  bound")
    for r in table:
        print(f"{r['strategy']:9}{fmt_bytes(r['device_bytes']):>13}{fmt_bytes(r['host_bytes']):>13}"
              f"{'yes' if r['fits'] else 'NO':>6}{1e3 * r['t_s']:>12.1f}{a.iters * r['t_s']:>14.2f}"
              f"  {r['bound']}")
    print(f"selector: {choice or 'nothing fits'}")
    return 0


def cmd_calibrate(a) -> int:
    rows = [r for r in load_runs(a.csv, a.filter) if r["status"] == "ok"]
    agg = aggregate_mixed(rows, a.metric, a.popcorn_metric)
    rates = defaultdict(list)  # name -> [(d, rate)]
    print(f"{'configuration':34}{'strategy':9}{a.metric:>12}  implied rate")
    for (_, s), g in sorted(agg.items(), key=lambda kv: (kv[0][1], ndk(kv[1]["row"]))):
        if s not in MODELED or g["ms"] is None:
            continue
        n, d, _ = ndk(g["row"])
        t = g["ms"] / 1e3
        if s == POPCORN:
            name, v, unit = "B_popcorn", 4 * n * n / t / 1e9, f"GB/s ({a.popcorn_metric})"
        elif s in ("inmem", "s1"):
            name, v, unit = f"B_gpu[{s}]", 4 * n * n / t / 1e9, "GB/s"
        elif s == "s2":
            name, v, unit = "B_pcie", host_bytes("s2", n, row_opts(g["row"])["tile"]) / t / 1e9, "GB/s"
        else:
            name, v, unit = "F_eff", 2 * n * n * d / t / 1e12, "TFLOP/s"
        rates[name].append((d, v))
        print(f"{config_label(g['row']):34}{s:9}{g['ms']:>12.3f}  {name} = {v:.4g} {unit}")
    if not rates:
        sys.exit("no ok runs of inmem/s1/s2/s3 to calibrate from")

    base = load_machine(a.base).prof if a.base else {}
    prof = {k: v for k, v in base.items() if k not in ("status", "description")}
    status = dict(base.get("status", {}))
    src = f"calibrated from {a.csv}" + (f" ({', '.join(a.filter)})" if a.filter else "") \
        + f", {a.metric}, {datetime.date.today().isoformat()}"
    for key, name in (("B_gpu_GBps", "B_gpu[inmem]"), ("B_pcie_GBps", "B_pcie"),
                      ("B_popcorn_GBps", "B_popcorn")):
        if rates.get(name):
            vals = [v for _, v in rates[name]]
            prof[key] = round(statistics.median(vals), 4)
            status[key] = f"{src}: median of {len(vals)} configs" + (
                f" (Popcorn timed by {a.popcorn_metric})" if name == "B_popcorn" else "")
    if rates.get("F_eff"):
        by_d = defaultdict(list)
        for d, v in rates["F_eff"]:
            by_d[d].append(v)
        table = [[d, round(statistics.median(v), 4)] for d, v in sorted(by_d.items())]
        prof["F_eff_TFLOPs"] = table if len(table) > 1 and not a.scalar_f \
            else round(statistics.median(v for _, v in rates["F_eff"]), 4)
        status["F_eff_TFLOPs"] = f"{src}: " + ("median per d over n" if isinstance(
            prof["F_eff_TFLOPs"], list) else f"median of {len(rates['F_eff'])} configs")
    if rates.get("B_gpu[s1]"):
        print(f"(s1 implied B_gpu, median: {statistics.median(v for _, v in rates['B_gpu[s1]']):.4g}"
              " GB/s; the profile takes B_gpu from inmem)")
    missing = [k for k in ("B_gpu_GBps", "B_pcie_GBps", "F_eff_TFLOPs") if k not in prof]
    if missing:
        sys.exit(f"no runs to calibrate {', '.join(missing)}; give --base MACHINE to keep its values")
    prof["description"] = (a.description or f"{a.name}: {src}")
    prof["status"] = status
    out = {a.name: dict(sorted(prof.items(), key=lambda kv: kv[0] in ("description", "status")))}
    # one [d, TFLOP/s] pair per line
    text = re.sub(r"\[\s+([-+.\deE]+),\s+([-+.\deE]+)\s+\]", r"[\1, \2]",
                  json.dumps(out, indent=2)) + "\n"
    if a.output:
        a.output.write_text(text, encoding="utf-8")
        print(f"wrote {a.output} (use --machine {a.output})")
    else:
        print(text, end="")
    return 0


def cmd_validate(a) -> int:
    m = load_machine(a.machine)
    agg = aggregate_mixed(load_runs(a.csv, a.filter), a.metric, a.popcorn_metric)
    out_rows, ratios, mem_err, feas = [], defaultdict(list), defaultdict(list), [0, 0]
    for (_, s), g in sorted(agg.items(), key=lambda kv: (kv[0][1], ndk(kv[1]["row"]))):
        if s not in modeled(m):
            continue
        r = g["row"]
        n, d, k = ndk(r)
        o = row_opts(r)
        dev = device_bytes(s, n, d, k, **o)
        host = host_bytes(s, n, o.get("tile", DEFAULT_TILE))
        budget, hbudget = num(r.get("budget_bytes")), num(r.get("host_budget_bytes"))
        fits = None
        if budget:
            fits = dev <= gpu_limit(int(budget)) and (not hbudget or host <= hbudget)
            feas[0] += fits == (g["status"] == "ok")
            feas[1] += 1
        pred = predict_row_ms(m, r, a.leading)
        ratio = g["ms"] / pred if g["ms"] is not None and pred else None
        if ratio is not None:
            ratios[s].append(ratio)
        if g["peak"] is not None:
            mem_err[s].append(g["peak"] - dev)
        out_rows.append({"strategy": s, "n": n, "d": d, "k": k,
                         "budget_gb": budget / GIB if budget else "", "status": g["status"],
                         "reps": g["reps"], "measured_ms": g["ms"], "predicted_ms": pred,
                         "ratio": ratio, "pred_device_bytes": dev, "device_peak": g["peak"],
                         "pred_host_bytes": host, "pred_fits": fits})

    print(f"machine {m.name}; {a.metric} vs predicted S time "
          f"({'leading-order' if a.leading else 'exact'} terms); ratio = measured / predicted")
    print(f"{'strategy':9}{'n':>8}{'d':>6}{'k':>5}{'budget':>8}{'measured':>12}{'predicted':>12}"
          f"{'ratio':>8}  memory")
    for o in out_rows:
        mem = ""
        if o["device_peak"] is not None:
            diff = o["device_peak"] - o["pred_device_bytes"]
            mem = "exact" if diff == 0 else f"peak {'+' if diff > 0 else ''}{diff:,.0f} B"
        if o["pred_fits"] is not None and o["pred_fits"] != (o["status"] == "ok"):
            mem += f" FEASIBILITY: predicted {'fits' if o['pred_fits'] else 'over'}, ran {o['status']}"
        budget = f"{o['budget_gb']:g}G" if o["budget_gb"] != "" else ""
        print(f"{o['strategy']:9}{o['n']:>8}{o['d']:>6}{o['k']:>5}{budget:>8}"
              f"{_f(o['measured_ms'], 12, 3)}{_f(o['predicted_ms'], 12, 3)}{_f(o['ratio'], 8, 2)}  {mem}")
    print("\nper strategy: measured/predicted ratio (1 = model exact, > 1 = slower than modeled)")
    for s in MODELED:
        if ratios[s]:
            v = ratios[s]
            print(f"  {s:6} {len(v):3} configs  median {statistics.median(v):6.2f}  "
                  f"range {min(v):.2f}-{max(v):.2f}")
    for s in MODELED:
        if mem_err[s]:
            e = mem_err[s]
            exact = sum(1 for x in e if x == 0)
            print(f"  {s:6} memory model exact for {exact}/{len(e)} configs"
                  + ("" if exact == len(e) else f", peak - model in [{min(e):,.0f}, {max(e):,.0f}] B"))
    if feas[1]:
        print(f"  feasibility (fits <-> ran ok): {feas[0]}/{feas[1]} agree")
    if a.output:
        with open(a.output, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            for o in out_rows:
                w.writerow({k: "" if v is None else v for k, v in o.items()})
        print(f"wrote {a.output}")
    return 0


def _f(v, w, p):
    return f"{v:>{w}.{p}f}" if isinstance(v, float) else f"{'-':>{w}}"


def exclude_rows(rows: list, excludes) -> list:
    """Drop rows matching any COL=VALUE (numeric compare when VALUE is a number)."""
    for flt in excludes:
        key, _, val = flt.partition("=")
        target = num(val)
        rows = [r for r in rows
                if not (num(r.get(key)) == target if target is not None else r.get(key) == val)]
    return rows


def cmd_select(a) -> int:
    m = load_machine(a.machine)
    cands = modeled(m) if not a.no_popcorn else STRATEGIES
    configs = defaultdict(dict)
    for path in a.csv:
        rows = exclude_rows(load_runs(path, a.filter), a.exclude)
        for (key, s), g in aggregate(rows, a.metric).items():
            if s in cands:
                configs[(str(path), key)][s] = g
    rows, hits, regrets, always = [], 0, [], defaultdict(int)
    for key, gs in sorted(configs.items(), key=lambda kv: (kv[0][0], ndk(next(iter(kv[1].values()))["row"]))):
        ran = {s: g["ms"] for s, g in gs.items() if g["ms"] is not None}
        # Candidates: strategies with a time under this metric, or over budget
        # (a strategy run but untimed by the metric, e.g. Popcorn by
        # iter_ms_med, cannot be scored and is left out).
        avail = [s for s in cands if s in gs
                 and (gs[s]["ms"] is not None or gs[s]["status"] == "over_budget")]
        if len(avail) < 2 or not ran:
            continue  # nothing to choose between, or nothing ran
        r0 = next(iter(gs.values()))["row"]
        n, d, k = ndk(r0)
        budget = num(r0.get("budget_bytes"))
        if not budget:
            sys.exit("runs.csv has no budget_bytes; rerun collect.py on reports from kkm with budgets")
        hb = num(r0.get("host_budget_bytes"))
        opts = {s: row_opts(gs[s]["row"]) for s in avail}
        choice, _ = choose(m, n, d, k, int(budget), int(hb) if hb else None,
                           candidates=avail, opts=opts, leading=a.leading)
        best = min(ran, key=ran.get)
        always[best] += 1
        got = ran.get(choice)
        regret = got / ran[best] - 1 if got is not None else None
        hits += choice == best
        if regret is not None:
            regrets.append(regret)
        src = Path(key[0]).parent.name if len(a.csv) > 1 else ""
        rows.append((config_label(r0), choice, best, regret, avail, src))
    if not rows:
        sys.exit("no configuration with two or more strategies measured")
    print(f"machine {m.name}; actual best by {a.metric}"
          + (f"; excluded {', '.join(a.exclude)}" if a.exclude else ""))
    print(f"{'sweep':14}{'configuration':36}{'selector':>9}{'best':>8}{'regret':>9}  candidates")
    for label, choice, best, regret, ss, src in rows:
        mark = "" if choice == best else "  <- miss"
        reg = "failed" if regret is None else f"{100 * regret:.1f}%"
        print(f"{src:14}{label:36}{choice or '-':>9}{best:>8}{reg:>9}  {','.join(ss)}{mark}")
    total = len(rows)
    print(f"\nselector accuracy: {hits}/{total} = {100 * hits / total:.1f}%")
    if regrets:
        print(f"regret over configs where its choice ran: median "
              f"{100 * statistics.median(regrets):.1f}%, mean {100 * statistics.mean(regrets):.1f}%, "
              f"max {100 * max(regrets):.1f}%")
    failed = sum(1 for r in rows if r[3] is None)
    if failed:
        print(f"choice did not run (over budget or not measured) in {failed} config(s)")
    print("for comparison, a fixed choice is best in: "
          + ", ".join(f"{s} {always[s]}/{total}" for s in MODELED if s in always))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def machine_arg(p):
        p.add_argument("--machine", default="a6000",
                       help="profile NAME in experiments/machines.json or path.json[:NAME] "
                            "(default %(default)s)")

    def runs_args(p, metric="s_ms_med", many=False):
        if many:
            p.add_argument("csv", type=Path, nargs="+",
                           help="runs.csv files from scripts/collect.py, pooled")
        else:
            p.add_argument("csv", type=Path, help="runs.csv from scripts/collect.py")
        p.add_argument("--filter", action="append", default=[], metavar="COL=VALUE",
                       help="keep only matching rows; repeatable")
        p.add_argument("--metric", default=metric,
                       help="measured time column, ms (default %(default)s)")
        if not many:
            p.add_argument("--popcorn-metric", default="iter_ms_mean",
                           help="time column for Popcorn rows, which have only "
                                "iter_ms_mean (default %(default)s)")

    p = sub.add_parser("limits", help="max n per strategy (Table 1) and crossover d")
    machine_arg(p)
    p.add_argument("--d", type=int, default=50)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--budgets", type=float, nargs="+", default=[24, 48], metavar="GB")
    p.add_argument("--host-budget-gb", type=float, help="default: the profile's host_budget_GiB")
    p.add_argument("--time-s", type=float, default=60, help="S3 time bound per iteration")
    p.set_defaults(fn=cmd_limits)

    p = sub.add_parser("predict", help="memory, fit and predicted time of each strategy")
    machine_arg(p)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--d", type=int, required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--budget-gb", type=float, default=24)
    p.add_argument("--host-budget-gb", type=float, help="default: the profile's host_budget_GiB")
    p.add_argument("--tile", type=int, default=DEFAULT_TILE)
    p.add_argument("--nbuf", type=int, default=DEFAULT_NBUF)
    p.add_argument("--s3-variant", type=int, default=DEFAULT_S3_VARIANT)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--leading", action="store_true", help="the proposal's leading-order terms")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("calibrate", help="fit B_gpu, B_pcie, F_eff from measured runs")
    runs_args(p)
    p.add_argument("--name", required=True, help="profile name to write")
    p.add_argument("--base", help="machine whose values are kept where no runs calibrate them")
    p.add_argument("--description")
    p.add_argument("--scalar-f", action="store_true",
                   help="one F_eff for all d instead of a table over d")
    p.add_argument("-o", "--output", type=Path, help="write the profile JSON here")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("validate", help="measured vs predicted time and memory, per run config")
    machine_arg(p)
    runs_args(p)
    p.add_argument("--leading", action="store_true")
    p.add_argument("-o", "--output", type=Path, help="also write the comparison as CSV")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("select", help="selector accuracy and regret against measured runs")
    machine_arg(p)
    runs_args(p, metric="iter_ms_med", many=True)
    p.add_argument("--exclude", action="append", default=[], metavar="COL=VALUE",
                   help="drop matching rows (e.g. n=40000: the calibration n); repeatable")
    p.add_argument("--no-popcorn", action="store_true",
                   help="leave Popcorn out of the candidates even if the profile models it")
    p.add_argument("--leading", action="store_true")
    p.set_defaults(fn=cmd_select)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
