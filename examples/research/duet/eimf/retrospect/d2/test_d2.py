"""Finite-state equivalence, genealogy and a ledger-backed end-to-end replay."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import canonical, compare, discover, formula, replay, search
from .cli import configure, dispatch
from .machine import ALPHABET, step
from .replay import BASE, CASE, CASE_SHA, INDEX_SHA, Life, Unavailable, compiled, pins


PARENT = 801273384651227916
CHILD = 810280583905968908
TASTER = 228905972925891556


class Machines(unittest.TestCase):
    def test_tracker_and_shortest_witness(self):
        self.assertEqual(formula(CHILD), formula("tracker:1"))
        self.assertEqual(compare(CHILD, "tracker:1")["verdict"], "MATCH")
        self.assertEqual(compare(CHILD, "tracker:1", budget=1)["verdict"], "UNKNOWN")
        diff = compare(PARENT, CHILD)
        self.assertEqual(diff["witness"], "b.b.A.A")
        a = b = 0
        for symbol in diff["witness"][:-1]:
            x, a = step(PARENT, a, symbol)
            y, b = step(CHILD, b, symbol)
            self.assertEqual(x, y)
        self.assertEqual((step(PARENT, a, "A")[0], step(CHILD, b, "A")[0]), (0, 1))

    def test_language_matters(self):
        self.assertEqual(compare(TASTER, "taster:1", "block")["verdict"], "MATCH")
        self.assertEqual(compare(TASTER, "taster:1", "free")["witness"], "baAA")
        self.assertNotEqual(formula(TASTER)["rule_id"], formula(TASTER, "block")["rule_id"])

    def test_minimizer_and_product_agree(self):
        # Include unreachable edits, named starts, all legal single-bit
        # variants at row zero and many distinct internal transition tables.
        cases = [0, 1, 3, 7, 6, 4, 1 | (1 << 59), TASTER, CHILD, PARENT,
                 "tracker:1", "tracker:3", "taster:1"]
        cases.extend(CHILD ^ (1 << i) for i in range(12, 60, 3))
        for domain in ("block", "free"):
            graphs = [canonical(g, domain) for g in cases]
            for i, g in enumerate(cases):
                for j, h in enumerate(cases[:i + 1]):
                    verdict = compare(g, h, domain)["verdict"]
                    self.assertEqual(verdict, "MATCH" if graphs[i] == graphs[j] else "DIFFERENT")
        for bad in (2, 5 << 3, 1 << 60, -1, True, "tracker:4", "taster:2"):
            with self.assertRaises(ValueError):
                canonical(bad)

    def test_cli_and_refusals(self):
        parser = configure(argparse.ArgumentParser())
        report = dispatch(parser.parse_args(["formula", hex(CHILD)]))
        self.assertEqual(report, formula(CHILD))
        self.assertNotIn(".", report["states"][0])
        for x in ALPHABET[:2]:
            self.assertEqual(step(CHILD, 0, x), (0, 0))


class Histories(unittest.TestCase):
    def test_interruption_regain_and_displaced_birth(self):
        def life(g, parent, born, end=0):
            return Life(g, parent, born, 0, end, 2 if end else 0, 0, 0)

        lives = [None, life(0, 0, 0, 21), life(1, 1, 1, 11), life(1, 1, 2, 2),
                 life(1, 1, 3), life(0, 2, 10), life(1 | 1 << 59, 4, 18), life(1, 5, 20)]
        report = search(lives, 1)
        self.assertEqual(report["terminal"], 3)
        self.assertEqual(report["summary"]["gains"], 4)
        self.assertEqual(report["summary"]["lost"], 2)
        self.assertEqual(report["examples"][0]["fate"], "kin_only")
        self.assertEqual(report["examples"][0]["kin"], 2)
        self.assertEqual(report["examples"][2]["continuous"], 2)
        self.assertEqual(search(lives, 1, condition="birth")["examples"][0]["serial"], 3)
        self.assertEqual(search(lives, 1, limit=0)["summary"], report["summary"])
        self.assertEqual(search(lives, 0)["founders"], 1)

    def test_pins(self):
        expected = pins()
        self.assertEqual(list(expected), [*range(6000000, 6000512), *range(7000000, 7001024)])
        self.assertEqual(expected[CASE], CASE_SHA)
        with patch(f"{pins.__module__}.INDEX_SHA", "0"*64):
            self.assertEqual(discover()["reason"], "PARITY_FAILED")

    def test_fail_closed(self):
        self.assertEqual(discover(6000512)["reason"], "OUT_OF_SCOPE")
        self.assertEqual(discover(7001024)["reason"], "OUT_OF_SCOPE")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ledger = root / "confirmation" / "ledger"
            ledger.mkdir(parents=True)
            rows = (BASE / "fixtures" / f"{CASE}.txt").read_bytes()
            path = ledger / f"{CASE}.txt"
            path.write_bytes(rows)
            (root / "sim.cpp").write_text("wrong source", encoding="utf-8")
            self.assertEqual(discover(shifts=root)["reason"], "UNSUPPORTED_MODEL")
            shutil.copyfile(BASE / "fixtures" / "sim.cpp", root / "sim.cpp")
            path.write_bytes(rows.replace(b" 4096 ", b" 4095 ", 1))
            self.assertEqual(discover(shifts=root)["reason"], "PARITY_FAILED")
            path.write_bytes(rows.splitlines(keepends=True)[0])
            self.assertEqual(discover(shifts=root)["reason"], "MISSING_EVIDENCE")
            # A request for raw data cannot fall back to the digest-only mode.
            self.assertEqual(discover(7000287, shifts=root)["reason"], "MISSING_EVIDENCE")
            (ledger / "7000280.txt").write_bytes(rows.replace(b"7000984 ", b"7000287 "))
            self.assertEqual(discover(7000287, shifts=root)["reason"], "PARITY_FAILED")

    @unittest.skipUnless(shutil.which("c++"), "D2 replay requires C++17")
    def test_reuse_across_panels(self):
        with compiled() as binary:
            for pool, tick, births in ((6000511, 779, 61), (7000287, 334, 19)):
                lives, e = replay(pool, binary=binary)
                self.assertEqual(e["ledger_sha256"], pins()[pool])
                self.assertEqual(e["census_index_sha256"], INDEX_SHA)
                self.assertFalse(e["raw_rows_checked"])
                self.assertEqual((e["last_tick"], e["births"], len(lives)), (tick, births, 257 + births))
                self.assertEqual(e["terminal_population"], 0)
            with self.assertRaises(Unavailable):
                replay(6000511, binary=binary._replace(program_sha256="wrong"))

    @unittest.skipUnless(shutil.which("c++"), "D2 replay requires C++17")
    def test_replay(self):
        lives, evidence = replay()
        self.assertEqual(evidence["census_rows_matched"], 3)
        self.assertTrue(evidence["raw_rows_checked"])
        self.assertEqual(evidence["ledger_sha256"], CASE_SHA)
        self.assertEqual((evidence["births"], evidence["edits"]), (210006, 48848))
        report = search(lives, "tracker")
        self.assertEqual((report["distinct_words"], report["distinct_rules"]), (39585, 9469))
        self.assertEqual(report["terminal"], 0)
        self.assertEqual(report["summary"], dict(gains=62, retained=0, kin_only=2, gone=60,
                         birth=2, first_read=7, different_action=7, selected=62, lost=62))
        first = report["examples"][0]
        self.assertEqual((first["serial"], first["parent"], first["slot"]), (151943, 151643, 12))
        self.assertEqual((first["tick"], first["end"], first["cause"]), (50427, 50427, "displaced"))
        self.assertIsNone(first["first_difference"])
        self.assertEqual(first["edited_bit"], 53)
        self.assertEqual(first["shortest_difference"], "b.b.A.A")
        all_rules = search(lives)
        self.assertEqual(all_rules["summary"]["gains"], 27087)
        self.assertEqual(all_rules["summary"]["different_action"], 15188)
        self.assertEqual(all_rules["terminal"], 256)


if __name__ == "__main__":
    unittest.main()
