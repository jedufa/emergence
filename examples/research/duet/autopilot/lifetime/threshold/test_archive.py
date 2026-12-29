"""Offline review of assigned origins, paired stock copies and exposure denominators."""
import json
import unittest
from unittest.mock import patch

from . import archive


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = archive.build()

    def test_denominators(self):
        result = self.result
        self.assertEqual(result["stock"], "8")
        self.assertFalse(result["execution_authority"])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        c = result["cohort"]
        self.assertEqual([c[k] for k in ("assigned", "early_losses", "sampled",
                                         "entry_losses", "entrants")], [512, 384, 128, 2, 126])
        origins = result["origins"]
        self.assertEqual(len({o["seed"] for o in origins}), 512)
        self.assertEqual(sum(not o["copies"] for o in origins), 384)
        losses = [o for o in origins if o["status"] == "entry_loss"]
        self.assertEqual([(o["seed"], o["uid"]) for o in losses],
                         [(1784231680, 166551), (1793242918, 161719)])
        for o in losses:
            self.assertEqual(len(o["copies"]), 12)
            self.assertTrue(all(b["ticks"] == b["net"] == 0 and not b["complete"]
                                for b in o["copies"]))

    def test_completion_and_feedback_are_distinct(self):
        s = self.result["switch"]
        self.assertEqual([s[k] for k in ("copies", "entry_losses", "complete",
                                        "complete_without_harvest", "complete_feedback",
                                        "complete_both", "complete_both_signs",
                                        "complete_both_signs_both_polarities")],
                         [256, 4, 146, 92, 39, 39, 12, 3])
        self.assertEqual([s[k] for k in ("ticks", "rest", "gather", "net")],
                         [13417, 11213, 805, -5624])
        self.assertEqual([(w["scheduled"], w["live"], w["correct"]) for w in s["windows"]],
                         [(4096, 3765, 1568), (4096, 3023, 1335), (4096, 2477, 1159)])
        self.assertEqual(s["windows"][0]["live_copies"], 252)
        for w in s["windows"]:
            self.assertTrue(w["both_signs_copies"] <= w["feedback_copies"]
                            <= w["gathering_copies"] <= w["live_copies"] <= s["copies"])
        paired = self.result["paired_vs_abundant"]
        self.assertEqual((paired["complete_gain"], paired["complete_loss"]), (77, 9))
        self.assertEqual(self.result["controls"]["sham"], dict(s, arm="sham"))
        self.assertEqual(set(self.result["controls"]), {"sham", "reset", "neutral",
                                                      "steady", "scrambled"})

    def test_individual_recount(self):
        result = archive.build("32")
        entrants = [o for o in result["origins"] if o["status"] == "exposed"]
        self.assertEqual(entrants[0]["window_ticks"], [57600, 57632, 57672])
        switched = [[r for r in o["copies"] if r["arm"] == "switch"] for o in entrants]
        self.assertTrue(all([r["polarity"] for r in pair] == [-1, 1] for pair in switched))
        self.assertEqual(sum(r["complete_both"] for pair in switched for r in pair), 89)
        self.assertEqual(sum(all(r["complete_both_signs"] for r in pair) for pair in switched), 1)
        self.assertEqual(result["switch"]["complete_both_signs_both_polarities"], 1)

    def test_abundant_and_terminal_decisions(self):
        result = archive.build("abundant")
        self.assertIsNone(result["paired_vs_abundant"])
        s = result["switch"]
        self.assertEqual((s["complete"], s["alive_at_end"], s["complete_without_harvest"]),
                         (78, 75, 0))

    def test_reject_unknown_stock_and_changed_receipt(self):
        for stock in ("", "4", 8, None):
            with self.assertRaisesRegex(ValueError, "stock"):
                archive.build(stock)
        with patch.object(archive, "_PIN", "0"*64):
            with self.assertRaisesRegex(ValueError, "unexpected digest"):
                archive.build()

    def test_detect_inconsistent_derived_table(self):
        read = archive.history._read

        def altered(name, *args):
            rows = read(name, *args)
            if name == "living/data/paired.csv":
                rows[0]["complete_gain"] += 1
            return rows

        with patch.object(archive.history, "_read", altered):
            with self.assertRaisesRegex(ValueError, "pairing drift"):
                archive.build()
