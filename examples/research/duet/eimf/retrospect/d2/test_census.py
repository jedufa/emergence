"""Cross-panel reduction, failure handling and historical parity of the full-rule reader."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ...records import digest
from . import census, census_audit, reduction
from .machine import canonical
from .replay import Unavailable


class CensusTests(unittest.TestCase):
    def test_inventory_and_refusals(self):
        self.assertEqual(census._pools(None, None), [*range(6000000, 6000512),
                                                    *range(7000000, 7001024)])
        for args in ((True, 1), (6000511, 2), (7001024, 1), (6000000, 0), (6000000, None)):
            with self.assertRaises(ValueError):
                census.build(*args)
        for kwargs in (dict(limit=101), dict(jobs=True), dict(jobs=0), dict(limit=-1)):
            with self.assertRaises(ValueError):
                census.build(**kwargs)
        with patch.object(census, "HEADER_SHA", "0"*64):
            self.assertEqual(census.build()["reason"], "PARITY_FAILED")
        with patch.object(census, "_prepare", side_effect=Unavailable("MISSING_EVIDENCE", "absent")):
            result = census.build()
            self.assertEqual((result["status"], result["assigned"]), ("UNKNOWN", 1536))
            self.assertNotIn("ranked", result)
        with patch.object(census_audit, "replay", side_effect=Unavailable("MISSING_EVIDENCE", "absent")):
            self.assertEqual(census_audit.case()["status"], "UNKNOWN")

    def test_cross_panel_denominators(self):
        # A rule gained twice in one population counts as one origin. A
        # founder in either panel disqualifies a rule from recurrent_lost.
        pools = (6000000, 6000001, 7000000)
        origins = [dict.fromkeys(reduction._totals([]), 0) | dict(pool=p, draw=None) for p in pools]

        def entry(word, pool, gains=1, founders=0):
            return b"".join(canonical(word)), pool, (
                word, gains+founders, gains, 0, 0, 0, 0, gains, gains, founders, 257, 1, 24)

        rows = [[entry(0, pools[0], 2), entry(1, pools[0])],
                [entry(1, pools[1]), entry(3, pools[1], 10)],
                [entry(0, pools[2]), entry(1, pools[2], founders=1)]]
        report = reduction.summarize(list(map(sorted, rows)), origins, 2)
        self.assertEqual(report["matched_graphs"], 3)
        self.assertEqual(report["gained_in_multiple_origins"], 2)
        self.assertEqual(report["overlap"]["gained_in_both"], 2)
        absent = "different_action_in_both_without_founders_absent_at_every_cutoff"
        self.assertEqual(report["overlap"][absent], 1)
        self.assertEqual(report["panels"]["confirmation"]["gained_in_multiple_origins"], 0)
        self.assertEqual(report["panels"]["discovery"]["gained_in_multiple_origins"], 1)
        self.assertEqual([x["representative"] for x in report["ranked"]], ["1", "0"])
        self.assertEqual([x["representative"] for x in report["recurrent_lost"]], ["0"])

    @unittest.skipUnless(shutil.which("c++"), "D2 replay requires C++17")
    def test_census_replay_and_checkpoint_integrity(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            census._prepare(folder, (6000003, 6000154, 7000984, 7000985), jobs=1)
            check = census_audit.crosscheck(folder, (6000003, 7000984))
            self.assertEqual(check["births"], 303 + 210006)
            self.assertEqual(census.build(6000003, 1, work=work)["totals"]["extinct"], 1)
            one = census.build(6000154, 1, work=work)
            self.assertEqual(one["tracker"]["first_zero_same_graph_at_cutoff"], 1)
            self.assertEqual(one["tracker"]["final_draw_hits"], 0)
            self.assertEqual(one["tracker_first_zero_reentries"][0]["serial"], 80529)
            report = census.build(7000984, 2, limit=2, work=work)
            self.assertEqual(report["status"], "COMPLETE")
            self.assertEqual(report["edge_sha256"], digest([
                [7000984, 210006, 48848, 27087, 16761, 15188, 197, 70],
                [7000985, 225893, 52837, 28789, 17722, 16302, 198, 42]]))
            self.assertEqual(report["matched_graphs"], 18025)
            self.assertEqual(report["gained_in_multiple_origins"], 158)
            self.assertEqual(report["gained_but_absent_at_every_cutoff"], 17551)
            totals = report["totals"]
            self.assertEqual((totals["gains"], totals["birth"], totals["different_action"]),
                             (55876, 395, 31490))
            self.assertEqual(report["ranked"][0]["representative"], "94633047362978572")
            self.assertEqual(report, census.build(7000984, 2, limit=2, jobs=2, work=work))
            short = census.build(7000984, 2, limit=0, work=work)
            self.assertEqual(short["totals"], totals)
            self.assertEqual(short["ranked"], [])
            path = folder / "7000985.d2z"
            path.write_bytes((folder / "7000984.d2z").read_bytes())
            bad = census.build(7000984, 2, work=work)
            self.assertEqual(bad["status"], "UNKNOWN")
            self.assertNotIn("totals", bad)
            path.write_bytes(b"truncated")
            self.assertEqual(census.build(7000985, 1, work=work)["reason"], "PARITY_FAILED")
            (folder / "plan.json").write_bytes(b"{}")
            self.assertEqual(census.build(7000984, 1, work=work)["reason"], "PARITY_FAILED")

    @unittest.skipUnless(shutil.which("c++"), "D2 replay requires C++17")
    def test_reentry(self):
        result = census_audit.case()
        self.assertEqual(result["status"], "COMPLETE")
        first, later = result["first"], result["first_retained"]
        self.assertEqual(first["rule_id"], later["rule_id"])
        self.assertNotEqual(first["word"], later["word"])
        self.assertEqual([x["serial"] for x in result["placements"]], [80529, 80530, 135407, 135789])
        self.assertEqual((first["tick"], first["end"], first["first_read"]), (25817, 25817, None))
        self.assertEqual((later["first_read"], later["first_difference"]), (40440, 40441))
        self.assertEqual(later["continuous"], 109)
        self.assertEqual(result["terminal"], 132)
        self.assertEqual("".join(x["offer"] for x in result["turns"]), "b.aB")
        final = result["turns"][-1]
        self.assertEqual((final["child_net"], final["copy_net"]), (6, -1))
