"""Finite behavior proofs for the leading recurrent lost graph."""

import unittest

from . import lost_rule as lost
from .machine import canonical, compare, step


class LostRuleTests(unittest.TestCase):
    def test_controller_rows_and_grammar_labels(self):
        proof = lost.build()
        self.assertEqual(proof["minimum_rows"], 3)
        self.assertEqual([(x["prefix"], x["A"], x["B"]) for x in proof["lower_bound"]],
                         [("", 0, 1), ("A.", 1, 0), ("b.", 0, 0)])
        self.assertEqual(proof["states"][1]["."], [0, 2])
        self.assertEqual(proof["states"][2]["A"], [0, 0])
        self.assertEqual(proof["states"][2]["b"], [0, 1])
        self.assertNotIn(".", proof["states"][2])
        for domain, labels in (("free", 5), ("block", 7)):
            result = proof["proofs"][domain]
            self.assertEqual(result["graph_labels"], labels)
            self.assertEqual(result["short"]["verdict"], "MATCH")
            self.assertEqual(result["first_parent"]["verdict"], "MATCH")
            self.assertEqual(canonical(lost.SHORT, domain), canonical(lost.WORD, domain))
            self.assertEqual(canonical(lost.SWITCH, domain), canonical(lost.WORD ^ (1 << 29), domain))
            self.assertEqual(result["differences"]["tracker:3"]["witness"], "b.A")
            self.assertEqual(result["differences"]["switch"]["witness"], "b.b")
            self.assertTrue(all(x["verdict"] == "DIFFERENT" for x in result["differences"].values()))

    def test_matched_prefix(self):
        for word in (lost.WORD, lost.SHORT, lost.SWITCH):
            a, row = step(word, 0, "b")
            b, row = step(word, row, ".")
            self.assertEqual((a, b), (1, 0))
            for symbol in ("B", "b"):
                self.assertEqual(step(word, row, symbol)[0], int(word == lost.SWITCH))

    def test_single_and_double_edits(self):
        self.assertEqual(lost._path(lost.WORD)["direct"], [8, 29])
        word = 676758036359250316
        self.assertEqual(compare(word, lost.WORD)["verdict"], "MATCH")
        candidate = lost._path(word)
        self.assertFalse(any(canonical(w) == canonical(lost.SWITCH) for _, w in lost._neighbors(word)))
        self.assertEqual(len(candidate["bits"]), 2)
        for bit in candidate["bits"]:
            word ^= 1 << bit
            canonical(word)
        self.assertEqual(str(word), candidate["candidate"])
        self.assertEqual(canonical(word), canonical(lost.SWITCH))
        with self.assertRaises(ValueError):
            lost.accessibility([lost.WORD]*381)
        with self.assertRaises(ValueError):
            lost._path(lost.SWITCH)
