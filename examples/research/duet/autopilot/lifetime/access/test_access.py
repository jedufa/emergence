from copy import deepcopy
import json
import unittest

from . import oracle, run
from ..reversal import census, native, protocol


class AccessTests(unittest.TestCase):
    def test_all_physical_attempts(self):
        for n in range(7):
            size = census.p.OFFSETS[n]
            original = [[0] * size, []]
            proposals = list(oracle.offered(original))
            self.assertEqual(len(proposals), 1 + 2 * size)
            self.assertEqual(len(set(proposals)), len(proposals))
            active = sum(oracle.expressed(original, *p) for p in proposals)
            self.assertEqual(active, 2 * (8 * n + n * (n + 1) // 2))

    def test_clamping_masking_and_restoration(self):
        strands = [[3] * 10, [2] * 10]
        self.assertEqual(oracle.modify(strands, 0, 0, 1), strands)
        self.assertFalse(oracle.expressed(strands, 0, 0, -1))
        self.assertFalse(oracle.expressed(strands, 0, 1, -1))
        self.assertTrue(oracle.expressed(strands, 0, 2, -1))
        changed = oracle.modify(strands, 0, 2, -1)
        self.assertEqual(oracle.modify(changed, 0, 2, 1), strands)
        self.assertEqual(strands, [[3] * 10, [2] * 10])

    def test_control_and_order(self):
        r = next(json.loads(l) for l in (census.late.HERE / "data/main.jsonl").read_text().splitlines()
                 if json.loads(l)["seed"] == 1728834538)
        cap = r["capture"]
        plan = protocol.schedule(r["seed"], "order")
        strands, n, _, _, base, _ = census.p.decode(cap)
        cold = dict(cap, factual_hidden=" ".join(["0"] * n), actual=str(native.winner(base)))
        result = native.assess(plan, cold)[0]
        measured = oracle.measure(strands, base, plan, "raw")
        oracle.audit(measured)
        self.assertEqual(measured[:2], [result["branches"]["informative"][k] for k in ("hits", "misses")])
        self.assertEqual(measured[12:15], [sum(g[k] for g in result["probes"])
                                          for k in ("hidden", "scores", "switches")])
        self.assertEqual(measured[-1], int(result["screen"]))
        for code in oracle.CODES:
            oracle.audit(oracle.measure(strands, base, plan, code))

    def test_corruption(self):
        values = [0] * 18
        oracle.audit(values)
        for k in (0, 2, 4, 8, 14, 15, 17):
            bad = list(values)
            bad[k] = 100
            with self.assertRaises(ValueError):
                oracle.audit(bad)
        with self.assertRaises(ValueError):
            list(oracle.verify_rows([], iter([b"1"]), "level"))

    def test_origin_weighting(self):
        a = dict(proposal=[-1, -1, 0], changed=0, expressed=0, arms={c: [0]*18 for c in oracle.CODES})
        b = deepcopy(a)
        b.update(changed=1, expressed=1)
        b["arms"]["both"][12:15] = [1, 1, 1]
        world = dict(seed=1, capture={"agent": "5"})
        one = run.individual(world, [a, b], 0)
        many = run.individual(dict(world, seed=2), [a] * 101, 0)
        empty = run.individual(dict(world, seed=3), [a], 0)
        lost = dict(seed=4, status="lost")
        report = run.summarize([one, many, empty, lost])
        self.assertEqual(report["interaction"]["switch"]["tested"], 1/3)
        self.assertEqual(report["interaction"]["switch"]["yield_per_assignment"], .25)
        self.assertEqual(report["arms"]["both"]["switch"]["gaining"], 1)
