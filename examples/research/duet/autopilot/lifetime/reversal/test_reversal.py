"""Fast checks of task ordering, oracle, controls and fail-closed accounting."""

from dataclasses import replace
import json
import unittest

from . import census, controls, native, protocol as q, study


def historical():
    lines = (census.late.HERE / "data/main.jsonl").read_text().splitlines()
    for line in lines:
        row = json.loads(line)
        if row["capture"]:
            yield row


class ReversalTests(unittest.TestCase):
    def test_plans(self):
        groups = census.assignments()
        self.assertEqual(512, len(set(groups["level"] + groups["order"])))
        for family in census.FAMILIES:
            changes = set()
            for seed in groups[family]:
                plan = q.schedule(seed, family)
                changes.add(plan.changes)
                self.assertEqual(len(plan.gather), 2)
                for i in range(0, 64, 4):
                    self.assertEqual(sorted(plan.cues[i:i + 4]), list(range(4)))
                    for k in range(4):
                        self.assertEqual(plan.target(k, i, "informative") + plan.target(k, i, "opposite"), 5)
                for i in plan.changes:
                    self.assertNotIn(i, q.GAP_AFTER)
                    for k in range(4):
                        self.assertNotEqual(plan.target(k, i, "informative"), plan.target(k, i-1, "informative"))
                self.assertTrue(all(18 < g <= 25 for g in plan.gaps))
            self.assertEqual(changes, {(16, 36), (20, 36), (16, 40), (20, 40)})

    def test_absence_and_misses(self):
        plan = q.schedule(12001, "order")
        score = q.evaluate(plan, 1, controls.factory(plan, "miss"))
        self.assertFalse(score["screen"])
        for branch in score["branches"].values():
            self.assertEqual((branch["misses"], branch["net"]), (64, -64))
            self.assertEqual(branch["latency"], [None, None])
        self.assertEqual(score["branches"]["informative"]["feedback"], "." * 64)
        for status, alive in (("lost", 0), ("ineligible", 1)):
            rec, blob, output = study.classify(plan, dict(capture=None, sample_active=alive), None)
            self.assertEqual((rec["status"], rec["uid"], rec["screen"], blob, output),
                             (status, None, False, b"", b""))

    def test_probes_and_shortcuts(self):
        for family in census.FAMILIES:
            plan = q.schedule(12001, family)
            for k in controls.KINDS:
                score = q.evaluate(plan, 1, controls.factory(plan, k))
                self.assertEqual(score["screen"], k in controls.POSITIVE)
                for probe in score["probes"]:
                    if k in controls.POSITIVE:
                        self.assertEqual(probe["both_correct"], 4)
                    elif k == "win-stay":
                        self.assertLessEqual(probe["both_correct"], 2)
                    else:
                        self.assertEqual(probe["both_correct"], 0)
                info, shuffled = [score["branches"][b] for b in ("informative", "scrambled")]
                self.assertEqual(sorted(info["feedback"]), sorted(shuffled["feedback"]))
                self.assertEqual(info, score["branches"]["sham"])
                if k == "one-shot":
                    self.assertEqual(info["post"], [12, 12])
                    self.assertEqual(info["latency"], [10, 10])
                if k == "inference":
                    self.assertEqual(info["post"], [15, 15])

    def test_timing_and_identity(self):
        plan = q.schedule(12002, "order")
        events, _ = q.play(plan, "informative", controls.factory(plan, "fixed")(False), [])
        for patch in (dict(uid=2), dict(births=1), dict(mutations=1), dict(cue=(12, 12)),
                      dict(choice=9), dict(feedback=-1), dict(elapsed=1)):
            corrupt = [replace(events[0], **patch), *events[1:]]
            with self.assertRaises(ValueError):
                q.audit(plan, corrupt, 1, "informative", events)
        with self.assertRaises(ValueError):
            q.audit(plan, events[1:], 1, "informative", events)

    def test_archive_rejection(self):
        for patch in (dict(agent="0"), dict(site="1024"), dict(width="7"), dict(first_strand="1 2"),
                      dict(factual_hidden="2048"), dict(actual="7")):
            row = next(historical())
            row["capture"].update(patch)
            with self.assertRaises(ValueError):
                census.strict(row, row["seed"])
        for key in ("roster", "frame_sha256", "prior_sha256"):
            row = next(historical())
            row[key] = row[key][:-1]
            with self.assertRaises(ValueError):
                census.strict(row, row["seed"])

    def test_deterministic_replay(self):
        for width in ("0", "1"):
            row = next(r for r in historical() if r["capture"]["width"] == width)
            plan = q.schedule(row["seed"], "level")
            a, message, truth = native.assess(plan, row["capture"])
            self.assertEqual(len(message.splitlines()), 44)
            self.assertEqual(len(truth.splitlines()), a["updates"])
            self.assertEqual(native.assess(plan, row["capture"]), (a, message, truth))
            self.assertEqual(native.winner([7] * 7), 0)

    def test_archived_ceiling(self):
        ceilings = [native.Model(r["capture"]).ceiling() for r in historical()]
        self.assertEqual([sum(r[k] for r in ceilings) for k in ("variable", "both", "gap_both")],
                         [12, 11, 8])

    def test_unreachable_and_feedback(self):
        cap = dict(next(historical())["capture"])
        cap["first_strand"] = "1 0 1 0 0 0 0 -1 0 -1"
        cap["second_strand"] = "0 0 0 0 0 0 0 0 0 0"
        cap["native_scores"] = "0 -1 -1 -1 -1 0 -1"
        cap.update(actual="0", factual_hidden="0")
        model = native.Model(cap)
        self.assertTrue(model.ceiling()["gap_both"])
        self.assertEqual(model.step((60,), 24, False), (-36,))
        self.assertEqual(model.step((60,), 24, True), (24,))
        self.assertEqual(native.winner(model.score((-36,))), 5)
        self.assertEqual(native.winner(model.score((24,))), 0)
        self.assertEqual(q.earned(5, 0), 12)
        self.assertEqual(q.earned(6, 0), 48)
        self.assertEqual(q.earned(0, 0), 84)


if __name__ == "__main__":
    unittest.main()
