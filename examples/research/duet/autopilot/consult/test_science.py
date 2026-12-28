"""Small table fixtures exercise the projection after native validation."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from consult.science import evaluate, observe


TARGET = [1, 0, -1, 1, 0, 0, 0]
OTHER = [1, 1, -2, 1, -1, 1, 0]


def table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Path(tmp.name)
        self.m = self.s / "mechanism"
        self.m.mkdir()

    def study(self, *origins):
        """One selected founder per pair of (signature, intact, altered, removal)."""
        rows = [dict(seed=21, living=0, carriers=0, forecast=None, behavioral=None,
                     end=None, restricted=None, changed=None),
                dict(seed=22, living=10, carriers=0, forecast=0, behavioral=0,
                     end=0, restricted=0, changed=3)]
        probes = []
        reviews = {}
        selected = []
        for seed, pair in enumerate(origins, 1):
            selected.append(seed)
            rows.append(dict(seed=seed, living=10, carriers=7, forecast=1, behavioral=1,
                             end=8, restricted=0, changed=4))

            def add(name, field, op, end, signature=None, altered=0):
                probes.append(dict(origin=seed, field=field, probe=name, op=op, end=end,
                                   signature=json.dumps(signature), altered=altered))

            add("intact", seed, "intact", 8)
            add("full", seed, "full", 0)
            add("all", seed, "all", 0)
            groups = {}
            for i, (sig, intact, altered, removal) in enumerate(pair):
                group = "known" if sig == TARGET else "other"
                if group not in groups:
                    add("remove_" + group, seed, "remove", 0, sig, 3)
                    groups[group] = dict(signature=sig, removal=0, retention=8, checks=[])
                field = 41 + i
                add(f"check_{i}_intact", field, "intact", intact)
                add(f"check_{i}_remove", field, "remove", removal, sig, altered)
                groups[group]["checks"].append(dict(field=field, intact=intact, remove=removal,
                                                   full=0, keep=3))
            reviews[str(seed)] = dict(seed=seed, control=8, fourth=2, probes=groups,
                                      questions=["What explains this effect?"])
        summary = dict(starts=len(rows), entrants=len(rows)-1)
        report = dict(controls=3*len(selected), eligible=selected, selected=selected,
                      executions=len(probes), challenge_world_ticks=52, review=reviews)
        table(self.s / "origins.csv", rows)
        (self.s / "summary.json").write_text(json.dumps(summary))
        if probes:
            table(self.m / "probes.csv", probes)
        (self.m / "report.json").write_text(json.dumps(report))

    def test_one_exception_refutes_strict_prediction(self):
        self.study([(TARGET, 8, 3, 0), (TARGET, 8, 2, 0)],
                   [(TARGET, 8, 3, 0), (TARGET, 8, 2, 7)])
        result = evaluate(self.s, self.m, TARGET, True)
        self.assertEqual(result["verdict"], "contradicted")
        self.assertTrue(result["fresh"])
        self.assertEqual(result["counts"]["selection_rate"], 0.5)
        self.assertEqual(result["counts"]["repeated_origins"], 1)
        self.assertEqual(result["counts"]["reversals"], 1)
        self.assertEqual(result["origins"][1]["contradictions"], 1)
        # One grouped request must carry the counterexample, not just a success.
        data = observe(self.s, self.m)
        (question,) = data["questions"]
        self.assertEqual(question["priority"], 0)
        record = data["evidence"][question["handle"]]
        self.assertEqual(record["signature"], TARGET)
        self.assertEqual(record["origin"]["seed"], 2)

    def test_split_signatures_cannot_be_pooled(self):
        split = [(TARGET, 8, 3, 0), (OTHER, 8, 2, 7)]
        self.study(split, split)
        result = evaluate(self.s, self.m, TARGET, False)
        self.assertEqual(result["verdict"], "unresolved")
        self.assertEqual(result["counts"]["losses"], 2)
        self.assertEqual(result["exclusions"], {"different_signature": 2})
        self.assertTrue(result["needs_targeted_protocol"])
        q = observe(self.s, self.m)["questions"]
        self.assertEqual([x["priority"] for x in q], [0, 1])

    def test_no_score_change_and_failed_controls_are_excluded(self):
        self.study([(TARGET, 0, 2, 0), (TARGET, 8, 0, 8)])
        result = evaluate(self.s, self.m, TARGET, False)
        self.assertEqual(result["verdict"], "unresolved")
        self.assertEqual(result["counts"]["informative"], 0)
        self.assertEqual(result["exclusions"], {"unchanged_scores": 1, "intact_extinct": 1})
        self.assertEqual(observe(self.s, self.m)["questions"][0]["priority"], 2)

    def test_empty_selection_and_failed_isolation(self):
        self.study()
        result = evaluate(self.s, self.m, TARGET, True)
        self.assertEqual(result["verdict"], "unresolved")
        self.assertEqual(result["counts"]["selected"], 0)
        self.assertEqual(observe(self.s, self.m)["questions"], [])
        self.study([])
        self.assertIsNone(observe(self.s, self.m)["questions"][0]["target"])
        self.assertEqual(evaluate(self.s, self.m, TARGET, True)["exclusions"], {"no_transfer": 2})

    def test_local_repeat_and_hidden_outcomes(self):
        self.study([(TARGET, 8, 3, 0), (TARGET, 6, 2, 0)])
        data = observe(self.s, self.m)
        (self.m / "unrevealed.json").write_text('{"future": "reversal"}')
        self.assertEqual(data, observe(self.s, self.m))
        self.assertTrue({"ordinary1", "extinct1"} <= data["evidence"].keys())
        self.assertEqual(evaluate(self.s, self.m, TARGET, False)["verdict"], "local_repeatability")

    def test_broken_projection_and_invalid_target(self):
        self.study([(TARGET, 8, 3, 0), (TARGET, 6, 2, 0)])
        with self.assertRaises(ValueError):
            evaluate(self.s, self.m, [True] * 7, True)
        path = self.m / "report.json"
        report = json.loads(path.read_text())
        report["review"]["1"]["probes"]["known"]["checks"][1]["field"] = 41
        path.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            observe(self.s, self.m)

    def test_survey_without_mechanism(self):
        self.study()
        data = observe(self.s, None)
        self.assertEqual(data["summary"]["selected_count"], 0)
        self.assertEqual(data["questions"], [])
