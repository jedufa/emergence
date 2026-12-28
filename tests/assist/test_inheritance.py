"""Offline investigation must be bounded, anchored and explicit about selection."""
import unittest
from unittest.mock import patch

from tools.assist import encode, inheritance, parser


def read(*words):
    args = parser().parse_args(["investigate", "inheritance", *map(str, words)])
    return args.handler(args)


class Inheritance(unittest.TestCase):
    def test_selected_uid(self):
        with patch("subprocess.run", side_effect=AssertionError("unexpected execution")):
            result = read("--case", 215917)
        self.assertEqual(result["pinned_inputs"], 43)
        self.assertEqual(result["case"]["first_no_match"], 381)
        self.assertEqual([x["ready"] for x in result["case"]["physical"]], [125, 119])
        self.assertEqual(result["immediate"]["energy_difference"], 0)
        self.assertLess(len(encode(result)), 2000)

    def test_counterevidence(self):
        result = read("--full")
        self.assertEqual(result["present"]["unmatched"], 0)
        self.assertEqual(result["absent"]["unmatched"], 11)
        self.assertIn(216473, result["unmatched"])
        self.assertEqual(result["endpoint"]["newborns"], 2)
        self.assertIn("selected", result["scope"])

    def test_inventory_drift(self):
        real = inheritance.read
        def damaged(path, *args):
            data = real(path, *args)
            return data+b" " if path.name == "payoffs.csv" else data
        with patch.object(inheritance, "read", side_effect=damaged), self.assertRaisesRegex(ValueError, "source drift"):
            inheritance.inventory(inheritance.ROOT)
