"""Small checks without a fresh world run or imports from the primary reader."""

import json
import unittest

from . import development, observer, run


class ReviewTests(unittest.TestCase):
    def test_stratified_draw(self):
        seeds = list(range(11))
        for family, unflagged, lost in (("level", [1, 4], [10, 9]), ("order", [0, 4], [2, 4])):
            self.assertEqual(run.draw(family, "unflagged", seeds[::-1]), unflagged)
            self.assertEqual(run.draw(family, "lost", seeds), lost)
            for group in ("ineligible", "flagged"):
                self.assertEqual(sorted(run.draw(family, group, seeds)), seeds)
            with self.assertRaises(ValueError):
                run.draw(family, "lost", seeds + [3])

    def test_miss_estimate(self):
        groups = dict(flagged=[], unflagged=list(range(11)), lost=list(range(11, 256)), ineligible=[])
        reviewed = [dict(stratum="unflagged", screen=True, informative_accuracy=True,
                         seed=4, differences=["screen"]),
                    dict(stratum="unflagged", screen=False, informative_accuracy=True, differences=[])]
        reviewed += [dict(stratum="lost", differences=[]) for _ in range(25)]
        stats = run.summarize(groups, reviewed)
        self.assertEqual(stats["disagreements"], [4])
        self.assertEqual(stats["missed"]["estimated_total"], 5.5)
        self.assertEqual(stats["missed"]["per_captured"], 0.5)
        self.assertEqual(stats["unflagged_informative_accuracy"]["estimated_total"], 11)
        self.assertEqual(run.upper_zero(11, 2), 8)
        self.assertEqual(run.upper_zero(10, 10), 0)
        self.assertEqual(run.upper_zero(0, 0), 0)

    def test_missing_is_not_tested(self):
        for ticks, live, status in ((57596, 0, "lost"), (57597, 1, "ineligible")):
            row = dict(ticks=ticks, sample_active=live, eligible=0, end_active=0, roster=[], capture=None)
            assay = dict(status=status, uid=None, screen=False,
                         census_sha256=observer.digest(observer.canonical(row)))
            self.assertEqual(run.stratum(row, assay), status)
            for patch in (dict(status="tested"), dict(screen=True), dict(uid=1)):
                with self.assertRaises(ValueError):
                    run.stratum(row, dict(assay, **patch))

    def test_birth_to_choice(self):
        # Historical fixture only. Birth-to-census receptor tape from replay.cpp.
        data = (run.HERE.parent / "longitudinal/data/main.jsonl").read_text()
        row = next(r for r in map(json.loads, data.splitlines()) if r["seed"] == 1728834538)
        cap = row["capture"]
        uid, slot, age, rank = min(row["roster"], key=lambda r: (r[3], r[0]))
        self.assertEqual(development.rank(row["seed"], uid), rank)
        history = [26, 31, 29, 34, 39, 36, 41, 36, 34, 34, 39,
                   39, 44, 44, 48, 48, 53, 53, 53, 53, 58, 58]
        fields = [list(map(int, cap[k].split())) for k in
                  ("native_scores", "first_strand", "second_strand", "factual_hidden")]
        data = [uid, slot, 57595-age, age, 290, 0, 96, *fields[0]]
        self.assertEqual(development.sample([data, *fields[1:], history]), cap)
        with self.assertRaises(ValueError):
            development.sample([data, *fields[1:], history[1:]])

        # A retrospective false appearance of adaptation under the weaker rule.
        net = observer.Controller(fields[1], fields[2], fields[0], 96)
        result = observer.assess("order", row["seed"], net, tuple(fields[3]))
        branches = result["branches"]
        main = branches["informative"]
        self.assertEqual((main["post"], main["last"], main["net"]), ([14, 12], [6, 6], 34))
        self.assertTrue(observer.accuracy(main))
        self.assertEqual(result["schedule"]["gaps"], [23, 19])
        # Post hoc descriptive fit. The first decision rests, then parity of
        # elapsed scalar updates reproduces every remaining choice.
        elapsed = [2 + 3*i + 23*(i >= 28) + 19*(i >= 48) for i in range(64)]
        parity = "0" + "".join("0" if t % 2 else "5" for t in elapsed[1:])
        self.assertEqual(main["actions"], parity)
        self.assertEqual(branches["opposite"]["post"], [2, 4])
        for arm in ("steady", "scrambled"):
            self.assertEqual(main["actions"], branches[arm]["actions"])
        self.assertEqual([gap["both_correct"] for gap in result["probes"]], [0, 0])
        self.assertFalse(result["screen"])
        self.assertEqual(run.examine("order", row, result, history)["differences"], [])
        flipped = dict(result, screen=True)
        self.assertEqual(run.examine("order", row, flipped, history)["differences"], ["screen"])

    def test_circuit_and_misses(self):
        net = observer.Controller([1, 0, 1, 0, 0, 0, 0, -1, 0, -1], [], [0] * 7, 96)
        self.assertEqual(net.advance((60,), [24]), (-36,))
        self.assertEqual(net.advance((60,), [24], False), (24,))
        self.assertEqual(net.advance((-1000,), [72]), (1023,))
        self.assertEqual([net.choose((x,))[0] for x in (-1, 0, 1)], [5, 0, 0])
        empty = observer.Controller([], [], [0, 0, 0, 0, 0, 0, 1], 96)
        for family in run.DESIGNS:
            result = observer.assess(family, 123, empty, ())
            self.assertFalse(result["screen"])
            self.assertEqual(result["branches"]["informative"]["feedback"], "."*64)
            for branch in result["branches"].values():
                self.assertEqual(branch["misses"], 64)
                self.assertEqual(branch["latency"], [None, None])

    def test_thresholds(self):
        pass_row = dict(first=[6, 6], last=[6, 6])
        good = dict(informative=pass_row, opposite=pass_row)
        probes = [dict(both_correct=3)] * 2
        self.assertTrue(observer.qualifies(good, probes))
        self.assertFalse(observer.qualifies(good, [probes[0], dict(both_correct=2)]))
        for bad in (dict(first=[7, 6], last=[5, 6]), dict(first=[6, 5], last=[6, 6])):
            self.assertFalse(observer.qualifies(dict(good, opposite=bad), probes))


if __name__ == "__main__":
    unittest.main()
