"""Recount archival probes and check control cases without starting any world."""
import json
import random
import unittest
from . import first, mechanism, run


def record(name):
    return json.loads((run.HERE/name).read_bytes())


class Retention(unittest.TestCase):
    def test_equal_input_and_one_reading(self):
        pair = ('s4333333333', 's')
        trace = [(0,x,[10000,0,0,0,0,0,0]) for x in (4,4,9)]
        rows,h,w = run.path(pair,trace)
        cases = run.probe(rows,h,w,[4,4,9],trace[2][2],2,1)
        self.assertEqual(cases["replace"][0],cases["replace"][1])
        self.assertEqual(cases["reset"][0],cases["reset"][1])
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            run.probe(rows,h,w,[4,4,9],trace[2][2],2,2)

    def test_sparse_against_dense(self):
        # Non-archived toy scores. Use both signed diagonal and silent links.
        rng = random.Random(46566)
        for width in range(7):
            pair = tuple('s'+''.join(str(rng.randrange(7)) for _ in range(width*(width+9)))
                         for _ in range(2))
            trace, vals = [], []
            from ..inheritance.last import score
            for _ in range(24):
                base = [rng.randrange(-999,1000) for _ in range(7)]
                win = score(pair,vals,base)[0]
                vals.append(rng.choice((1,2,512,1023)))
                trace.append((win,vals[-1],base))
            rows,h,w = run.path(pair,trace)
            for gap in (1,2,6,8,12,16):
                for t in (gap+1, 23):
                    base = trace[t][2]
                    probes = run.probe(rows,h,w,vals,base,t,gap)
                    for key,(a,b) in probes.items():
                        expected = run.variant(pair,vals[:t],gap,key,base)
                        self.assertEqual(expected,((a[0],a[1][0]),(b[0],b[1][0])))

    def test_first_choices(self):
        result = record("first.json")
        n = result["counts"]["replace"]
        self.assertEqual(n["delayed_strict"], 3)
        self.assertEqual(n["delayed_people"], 2)
        self.assertEqual(result["known"]["first"], 260)
        self.assertEqual(result["counts"]["sham"]["delayed_people"], 0)
        self.assertEqual([(x["uid"],x["gap"]) for x in result["delayed"]
                          if x["probe"]=="replace"],[(216255,137),(216255,8),(216457,83)])
        for k,r in result["counts"].items():
            self.assertEqual(r.get("diverged",0),sum(result["gaps"][k].values()))

    def test_primary_coverage(self):
        r = record("results.json")
        self.assertEqual((r["members"],r["decisions"]),(487,66191))
        self.assertEqual(len(r["contrasts"]), 30)
        primary, = [a for a in r["contrasts"] if a["gap"]==6 and a["probe"]=="replace"]
        self.assertEqual([primary[k] for k in ("decisions","people","strict","strict_people")],
                         [62855,464,2,2])
        for item in r["contrasts"]:
            self.assertEqual(item["strict"]>0,item["first"] is not None)

    def test_reconstruct_mechanism(self):
        saved = record("mechanism.json")
        self.assertEqual(json.loads(json.dumps(mechanism.generate())), saved)
        for case in saved:
            self.assertTrue(all(case["linear_exact"]) and case["impulse_exact"])
            self.assertEqual(case["first_action"],case["target"])
            self.assertTrue(case["controls"]["clamp_4"]["identical_factual_end"])
            self.assertTrue(case["controls"]["restore"]["restored_path"])
            self.assertLess(case["maximum_absolute"],1023)
            self.assertEqual(sum(map(len,case["dose_sets"].values())),32)
            self.assertEqual(sum(case["position_counts"].values()),case["target"]-7)

    def test_invalid_factual_winner(self):
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            run.path(('s','s'),[(1,12,[0]*7)])


if __name__ == "__main__":
    unittest.main()
