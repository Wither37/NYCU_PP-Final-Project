#!/usr/bin/env python3
"""Checks for scripts/costmodel.py. Stdlib only, no GPU:

    python3 scripts/test_costmodel.py

The leading-order model must reproduce the numbers in proposal/hardware.md
Section 4, so the code and the proposal cannot drift apart silently.
"""
from __future__ import annotations

import csv
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import costmodel as cm  # noqa: E402

GIB = cm.GIB


class ProposalNumbers(unittest.TestCase):
    """hardware.md Section 4, with the a6000 profile."""

    def setUp(self):
        self.m = cm.load_machine("a6000")

    def test_crossovers(self):
        self.assertAlmostEqual(cm.crossover_d(self.m, "inmem"), 56.98, places=2)
        self.assertAlmostEqual(cm.crossover_d(self.m, "s2"), 737.28, places=2)

    def test_max_n_leading(self):
        for gb, inmem, s1 in ((24, 76_145, 107_686), (48, 107_686, 152_291)):
            lim = cm.gpu_limit(gb * GIB)
            self.assertEqual(math.isqrt(lim // 4), inmem)
            self.assertEqual(math.isqrt(lim // 2), s1)
        self.assertEqual(math.isqrt(self.m.host_budget // 2), 550_268)

    def test_worked_example(self):  # Section 4.5, n = 215,373, d = 50
        n, d = 215_373, 50
        t2 = cm.s_time_s(self.m, "s2", n, d, leading=True)
        t3 = cm.s_time_s(self.m, "s3", n, d, leading=True)
        self.assertAlmostEqual(1e3 * t2, 3534.1, places=1)
        self.assertAlmostEqual(1e3 * t3, 239.7, places=1)
        self.assertAlmostEqual(t2 / t3, 14.7, places=1)

    def test_acoustic_fit(self):  # Section 4.6
        n = 78_823
        self.assertAlmostEqual(cm.device_bytes("inmem", n, 50, 100, leading=True) / GIB, 23.15,
                               places=2)
        for gb, fits in ((24, False), (48, True)):
            choice, table = cm.choose(self.m, n, 50, 100, gb * GIB, candidates=["inmem"],
                                      leading=True)
            self.assertEqual(choice is not None, fits)


class Memory(unittest.TestCase):
    def test_upper_tile_elems_brute_force(self):
        for n, T in ((1, 4), (7, 3), (4096, 4096), (10_000, 4096), (8193, 1024), (5, 8)):
            edges = cm.tile_edges(n, T)
            brute = sum(edges[i] * edges[j] for i in range(len(edges))
                        for j in range(i, len(edges)))
            self.assertEqual(cm.upper_tile_elems(n, T), brute, (n, T))

    def test_s1_reads_exactly_4n2(self):
        # rows pass over every upper tile + columns pass over the off-diagonal ones
        for n, T in ((10_000, 4096), (8193, 1024)):
            sq = sum(e * e for e in cm.tile_edges(n, T))
            upper = cm.upper_tile_elems(n, T)
            self.assertEqual(upper + (upper - sq), n * n)

    def test_exact_at_least_leading(self):
        for s in ("inmem", "s1", "s3"):
            self.assertGreater(cm.device_bytes(s, 50_000, 50, 10),
                               cm.device_bytes(s, 50_000, 50, 10, leading=True))
        self.assertGreater(cm.host_bytes("s2", 50_000), cm.host_bytes("s2", 50_000, leading=True))


class FTable(unittest.TestCase):
    def machine(self, f):
        return cm.Machine("t", {"B_gpu_GBps": 500, "B_pcie_GBps": 25, "F_eff_TFLOPs": f})

    def test_interpolation(self):
        m = self.machine([[16, 30], [512, 40], [1024, 15]])
        self.assertEqual(m.F_eff(4), 30e12)       # clamped below
        self.assertEqual(m.F_eff(4096), 15e12)    # clamped above
        self.assertAlmostEqual(m.F_eff(512), 40e12)
        self.assertAlmostEqual(m.F_eff(math.sqrt(512 * 1024)), 27.5e12)  # log-midpoint

    def test_constant_table_matches_scalar(self):
        a, b = self.machine(20), self.machine([[1, 20], [4096, 20]])
        for other in ("inmem", "s2"):
            self.assertAlmostEqual(cm.crossover_d(a, other), cm.crossover_d(b, other), places=3)


def write_runs(path: Path, runs):
    cols = ["run_id", "rep", "p_budget_gb", "p_d", "p_n", "p_strategy", "status", "contended",
            "strategy", "n", "d", "k", "s_ms_med", "iter_ms_med", "device_peak", "budget_bytes",
            "host_budget_bytes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, (s, n, d, status, ms, gb) in enumerate(runs):
            w.writerow({"run_id": f"r{i}", "rep": 0, "p_budget_gb": gb, "p_d": d, "p_n": n,
                        "p_strategy": s, "status": status, "contended": False, "strategy": s,
                        "n": n, "d": d, "k": 10, "s_ms_med": ms, "iter_ms_med": ms,
                        "device_peak": cm.device_bytes(s, n, d, 10) if status == "ok" else "",
                        "budget_bytes": gb * GIB, "host_budget_bytes": 64 * GIB})


class Commands(unittest.TestCase):
    def run_cmd(self, *argv):
        sys.argv = ["costmodel.py", *argv]
        buf = io.StringIO()
        with redirect_stdout(buf):
            cm.main()
        return buf.getvalue()

    def test_select_validate_calibrate(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "runs.csv"
            # n=40k fits in-memory at 24G; n=80k does not. s3 wins at d=16, inmem at d=512.
            write_runs(csv_path, [
                ("inmem", 40_000, 16, "ok", 9.0, 24), ("s2", 40_000, 16, "ok", 130.0, 24),
                ("s3", 40_000, 16, "ok", 2.0, 24),
                ("inmem", 40_000, 512, "ok", 9.0, 24), ("s2", 40_000, 512, "ok", 130.0, 24),
                ("s3", 40_000, 512, "ok", 90.0, 24),
                ("inmem", 80_000, 16, "over_budget", "", 24), ("s2", 80_000, 16, "ok", 500.0, 24),
                ("s3", 80_000, 16, "ok", 8.0, 24),
            ])
            out = self.run_cmd("select", str(csv_path))
            self.assertIn("selector accuracy: 3/3 = 100.0%", out)
            out = self.run_cmd("validate", str(csv_path))
            self.assertIn("memory model exact for 2/2", out)
            self.assertIn("feasibility (fits <-> ran ok): 9/9 agree", out)
            prof = Path(tmp) / "m.json"
            self.run_cmd("calibrate", str(csv_path), "--name", "fit", "-o", str(prof))
            fit = json.loads(prof.read_text(encoding="utf-8"))["fit"]
            self.assertAlmostEqual(fit["B_gpu_GBps"], 4 * 40_000 ** 2 / 9e-3 / 1e9, places=2)
            self.assertEqual([d for d, _ in fit["F_eff_TFLOPs"]], [16, 512])
            m = cm.load_machine(f"{prof}:fit")
            self.assertAlmostEqual(m.F_eff(512), 2 * 40_000 ** 2 * 512 / 90e-3, delta=1e8)


class PopcornTerm(unittest.TestCase):
    """The Popcorn baseline term (B_popcorn) and its memory model."""

    def machine(self, bp=600.0):
        prof = dict(cm.load_machine("a6000").prof, B_popcorn_GBps=bp)
        return cm.Machine("t", prof)

    def test_absent_without_rate(self):
        m = cm.load_machine("a6000")
        self.assertNotIn("popcorn", cm.modeled(m))
        self.assertIn("popcorn", cm.modeled(self.machine()))

    def test_time_and_crossover(self):
        m = self.machine(600.0)
        n = 40_000
        self.assertAlmostEqual(cm.s_time_s(m, "popcorn", n, 50), 4 * n * n / 600e9)
        # 2 n^2 d / F = 4 n^2 / B  <=>  d = 2 F / B
        self.assertAlmostEqual(cm.crossover_d(m, "popcorn"), 2 * m.F_scalar / 600e9, places=6)

    def test_memory_second_buffer_for_syrk(self):
        n, k = 40_000, 10
        base = cm.base_device_bytes(n, 256, k)
        # n / d = 156 > 100: GEMM, one K
        self.assertEqual(cm.device_bytes("popcorn", n, 256, k),
                         base + 4 * n * n + cm.POPCORN_EXTRA)
        # n / d = 400 / 1 ... d = 400 gives exactly 100: SYRK, two K
        self.assertEqual(cm.device_bytes("popcorn", n, 400, k),
                         cm.base_device_bytes(n, 400, k) + 8 * n * n + cm.POPCORN_EXTRA)
        # MNIST at 24 GB: Popcorn does not fit, our inmem does (measured 2026-12-07)
        lim = cm.gpu_limit(24 * cm.GIB)
        self.assertGreater(cm.device_bytes("popcorn", 60_000, 780, k), lim)
        self.assertLessEqual(cm.device_bytes("inmem", 60_000, 780, k), lim)


if __name__ == "__main__":
    unittest.main(verbosity=1)
