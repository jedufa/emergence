"""Factual donations, repeated ancestry and endpoint censoring."""
import json
import unittest

from . import descent as d


def example():
    # 1 gives the very same side to 3 and 4. Child 5 gets it only through
    # the second donation. Child 6 gets two copies through the first.
    return dict(seed=1, first_child=3, entry=[[1, "s", "s"], [2, "s", "s"]],
                donors=[[3, 4], [6, 3], [9, 7], [8, 6], [13, 10]], last=[7, 4, 6, 5])


class Descent(unittest.TestCase):
    def test_donation_and_person_units(self):
        events = {(1, 3), (2, 3), (3, 4), (1, 4), (3, 6)}
        out = d.at_endpoint(example(), events, 4)
        self.assertEqual([(r["parent"], r["child"]) for r in out["pairs"]], sorted(events))
        self.assertEqual([(r["direct"], r["pedigree"], r["strand"]) for r in out["pairs"]],
                         [(0, 4, 3), (1, 4, 3), (0, 4, 1), (1, 4, 2), (1, 2, 2)])
        self.assertEqual(out["union"], dict(direct=[4, 6], pedigree=[4, 5, 6, 7],
                                            strand=[4, 5, 6, 7]))
        self.assertEqual(out["summary"], dict(events=5, parents=3, children=3,
                         direct_pairs=3, pedigree_pairs=5, strand_pairs=5,
                         direct=2, pedigree=4, strand=4))
        for event, expected in [((1, 3), [4, 6, 7]), ((1, 4), [4, 5, 7]),
                                ((2, 3), [5]), ((3, 4), [4, 6]), ((3, 6), [6, 7])]:
            self.assertEqual(d.at_endpoint(example(), {event}, 4)["union"]["strand"], expected)

    def test_other_path_or_extinct(self):
        data = dict(example(), last=[5])
        out = d.at_endpoint(data, {(1, 3)}, 1)
        self.assertEqual(out["pairs"], [dict(parent=1, child=3, donor_side=1, child_side=0,
                                             direct=0, pedigree=1, strand=0)])
        out = d.at_endpoint(data, {(4, 5)}, 0)
        self.assertEqual(out["endpoint"], 0)
        self.assertEqual(out["union"], {k: [] for k in d.OUTCOMES})
        self.assertTrue(all(out["pairs"][0][k] == 0 for k in d.OUTCOMES))
        self.assertEqual(d.at_endpoint(data, set(), 1)["pairs"], [])

    def test_reject(self):
        for events in ({(1, 3), (2, 4)}, {(1, 2)}, {(1, 8)}, {(True, 3)}, {(1, 3.0)}):
            with self.assertRaises(ValueError):
                d.at_endpoint(example(), events, 4)
        for donors in ([[2, 3]], [[6, 4]], [[3, 0]], [[3, 4.0]], [[3]]):
            with self.assertRaises(ValueError):
                d.at_endpoint(dict(example(), last=[], donors=donors), set(), 0)
        for last, active in (([5, 5], 2), ([8], 1), ([5], 2)):
            with self.assertRaises(ValueError):
                d.at_endpoint(dict(example(), last=last), set(), active)

    def test_archives(self):
        # Both parents of the latest child in each last snapshot. No later
        # individual in that snapshot could descend from that child.
        sizes = []
        for path in sorted(d.source.DATA.glob("[0-9]*.json")):
            data = json.loads(path.read_bytes())
            events = set()
            if data["last"]:
                child = max(data["last"])
                sides = data["donors"][child-data["first_child"]]
                events = {(code//2, child) for code in sides}
            out = d.trace(data, events)
            sizes.append(out["endpoint"])
            expected = [child] if out["endpoint"] else []
            self.assertEqual(out["union"], {k: expected for k in d.OUTCOMES})
            for k in d.OUTCOMES:
                self.assertEqual(out["summary"][k+"_pairs"], 2*len(expected))
        self.assertEqual(sorted(sizes), [0]*16+[487])

    def test_drift(self):
        data = json.loads((d.source.DATA / "2936007318.json").read_bytes())
        data["last"] = []
        with self.assertRaises(ValueError):
            d.trace(data, set())


if __name__ == "__main__":
    unittest.main()
