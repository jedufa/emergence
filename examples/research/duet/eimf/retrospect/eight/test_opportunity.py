"""Recheck turn access, censoring, constrained witnesses and archival parity."""
import shutil
import unittest
from unittest.mock import patch

from . import opportunity as op
from .native import CASE, Unavailable
from .witness import opportunity, shortest


def _event(n=3, *, birth=10, removal=2):
    # The only edit changes the destination after declining A.
    prior = "04" + "0"*54
    child = prior[:8] + "1" + prior[9:]
    return dict(code=child, prior=prior, tick=birth, end=birth+n if removal else 0,
                removal=removal, children=0, decisions=n, arm=0)


class Opportunities(unittest.TestCase):
    def test_compare_to_first_choice_check_full_life(self):
        turns = [[11, -1, 1, 0, 0, -1, 64], [12, 1, 1, 1, 1, 6, 63],
                 [13, 0, 1, 0, 0, -1, 69]]
        event = op.compare(_event(), turns)
        self.assertEqual(event["first_row_difference"], 1)
        self.assertEqual(event["first_choice"]["delta"], 7)
        self.assertEqual(event["first_choice"]["step"], 2)
        self.assertEqual(len(shortest(event)), 2)
        # Disagreement does not stop independent checking of the real life.
        turns[2][-1] += 1
        with self.assertRaises(Unavailable):
            op.compare(_event(), turns)
        with self.assertRaises(Unavailable):
            op.compare(_event(), turns[:2])

    def test_lost_or_censored(self):
        self.assertEqual(op.compare(_event(0), [])["outcome"], "displaced_at_birth")
        self.assertEqual(op.compare(_event(0, birth=op.END, removal=0), [])["outcome"], "censored")
        self.assertEqual(opportunity(_event(1))["category"], "too_few_turns")
        self.assertEqual(opportunity(_event(2))["category"], "long_enough")
        death = _event(64, removal=1)
        life = [[11+i, 1, 1, 0, 0, -1, 64-i] for i in range(64)]
        self.assertEqual(op.compare(death, life)["outcome"], "same_to_death")
        with self.assertRaises(Unavailable):
            op.compare(dict(death, removal=2), life)

    def test_hypothetical_payoff_flip(self):
        # Historical entrant 292560. The broad language allows a switch on
        # turn two even though no pause intervened. Neither physical arm does.
        case = dict(code="41410141025370216213262312033234011340215617076500033130",
                    prior="41410141025370216213262312033234011340215617076500233130",
                    decisions=49)
        for arm in (0, 1):
            proof = opportunity(dict(case, arm=arm))
            self.assertEqual(proof["category"], "outside_offer_rules")
            self.assertEqual(proof["abstract_witness"][:2], [[1, -1], [-1, 1]])
        with patch.object(op, "ARCHIVE", {"G": (1, "0"*64)}):
            with self.assertRaises(Unavailable):
                op._verify([["G", "x"]])

    def test_unavailable(self):
        self.assertEqual(op.build(True)["status"], "UNKNOWN")
        self.assertEqual(op.build(jobs=0)["status"], "UNKNOWN")
        with patch.object(op, "_scan", return_value=[]):
            self.assertEqual(op.build()["status"], "UNKNOWN")

    @unittest.skipUnless(shutil.which("c++"), "eight-row replay requires C++17")
    def test_native_extension(self):
        payload = op.build(CASE, events=True)
        self.assertEqual(payload["status"], "COMPLETE")
        self.assertFalse(payload["full_archive_matched"])
        self.assertEqual(payload["rows_matched"], 9)
        self.assertEqual(payload["totals"]["gains"], 164)
        self.assertEqual(payload["totals"]["retained"], 5)
        self.assertEqual(payload["totals"]["carriers"], 89)
        case = next(e for e in payload["events"] if e["serial"] == 498768)
        self.assertEqual(case["decisions"], 36)
        self.assertEqual(case["edited_bit"], 74)
