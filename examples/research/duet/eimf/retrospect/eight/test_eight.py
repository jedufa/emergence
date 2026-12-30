"""Coverage, rule discrimination and full historical replay checks."""

from hashlib import sha256
import shutil
import unittest
from unittest.mock import patch

from . import _classifier, _counts, build
from .native import CASE, PINS, REPEAT_SHA, _driver, _read, pins, rules


class Eight(unittest.TestCase):
    def test_pins_and_domains(self):
        expected = set(range(9200000, 9200256)) | set(range(9300000, 9300256))
        self.assertEqual(pins().keys(), expected)
        self.assertEqual(pins()[CASE], PINS["fixtures/9300249.txt"])
        self.assertEqual(len(_read("fixtures/9300249.txt").splitlines()), 9)
        self.assertEqual(sha256(("#define SPLIT\n" + _read("fixtures/original0.cpp"))
                                .encode()).hexdigest(), REPEAT_SHA)
        self.assertEqual(_driver(True), "#define SPLIT\n" + _driver(False))
        self.assertEqual([(t["mask"], t["guess"]) for t in rules()],
                         [(m, s) for m in (*range(16), 24) for s in range(4)])

    def test_discrimination(self):
        label = _classifier(rules())
        self.assertEqual(label("0" * 56), (None, None))
        self.assertEqual(label("14146114300707141161162061332603673671454123167765347433"), (8, 0))
        self.assertEqual(label("14146114300707141161162021332603673671454123167765347433"), (24, 0))

    def test_unknown_and_zero_turn(self):
        self.assertEqual(build(0)["status"], "UNKNOWN")
        with patch.dict(PINS, {"fixtures/rules.json": "0"*64}):
            self.assertEqual(build()["reason"], "DIGEST_MISMATCH")
        records = [dict(tick=40, end=40, entrant=0, terminal=0),
                   dict(tick=41, end=0, entrant=0, terminal=1)]
        self.assertEqual(_counts(records)["zero_turn_losses"], 1)
        self.assertEqual(_counts(records)["retained_families"], 1)

    @unittest.skipUnless(shutil.which("c++"), "eight-row replay requires C++17")
    def test_paired_replay(self):
        report = build(include_gains=True)
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(report["evidence"]["census_rows_matched"], 9)
        clean, exposed = report["arms"]
        self.assertEqual((clean["births"], clean["gains"]), (526278, 0))
        self.assertEqual((exposed["births"], exposed["gains"]), (534217, 164))
        self.assertEqual((exposed["retained_families"], exposed["terminal_carriers"]), (5, 89))
        self.assertEqual(exposed["zero_turn_losses"], 0)
        self.assertEqual(len(exposed["retained_carriers"]), 89)
        self.assertEqual(exposed["matched_draw"]["serial"], 534318)
        by_id = {x["serial"]: x for x in exposed["events"]}
        for serial, before, after, remaining in ((498768, 24, 8, 0), (531888, 8, 24, 5)):
            event = by_id[serial]
            self.assertEqual((event["prior_mask"], event["mask"]), (before, after))
            self.assertEqual((event["edited_bit"], event["terminal"]), (74, remaining))
