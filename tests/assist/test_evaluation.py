"""Synthetic private sessions only, including incomplete and rejected tasks."""
import contextlib
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import evaluation, main


class Evaluation(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.document = self.root/"PRIVATE-study.json"
        self.study = dict(schema="assist.evaluation.v1", pairs=[self.pair("a")])
        self.task = self.study["pairs"][0]

    def session(self, key, tokens, version="1", model="PRIVATE-model"):
        path = self.root/f"PRIVATE-{key}.jsonl"
        events = [
            dict(type="session_meta", payload=dict(id="PRIVATE-"+key, cli_version=version)),
            dict(type="turn_context", payload=dict(model=model)),
            dict(type="response_item", payload=dict(type="function_call", name="PRIVATE-tool")),
            dict(type="event_msg", payload=dict(type="token_count", info=dict(total_token_usage=dict(
                input_tokens=3*tokens//4, cached_input_tokens=tokens//4, output_tokens=tokens//4, total_tokens=tokens)))),
        ]
        path.write_text("".join(json.dumps(r)+"\n" for r in events))
        return path.name

    def pair(self, key):
        def side(suffix, tokens, allowance):
            return dict(sessions=[self.session(key+suffix, tokens)], accepted=True, allowance_pct=allowance,
                        defects=0, failed_reviews=0, recovery_failures=0, critical_misses=0, retries=0, rework=0)
        return {"id":"PRIVATE-task"+key, "class":"research", "kind":"repair", "matched":True, "first":"after",
                "before":side("1", 500, 10), "after":side("2", 200, 4)}

    def run_study(self, study=None, full=False):
        self.document.write_text(json.dumps(self.study if study is None else study))
        result = evaluation.evaluate(self.document, full)
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertNotIn("ok", result)
        return result

    def test_paired_totals_and_sessions_across_retries(self):
        other = self.pair("b")
        other["class"] = "engineering"
        other["after"]["sessions"].append(self.session("retry", 50))
        other["after"].update(accepted=False, failed_reviews=1, retries=1, rework=1)
        self.study["pairs"].append(other)
        result = self.run_study(full=True)
        self.assertEqual(len(result["details"]), 2)
        science = result["by_class"]["research"]
        self.assertEqual(science["reduction_pct"], 60)
        self.assertEqual(science["before"]["input_per_accepted"], 375)
        self.assertEqual(science["after"]["accepted_per_10pct"], 2.5)
        self.assertEqual(science["accepted_per_allowance_factor"], 2.5)
        engineering = result["by_class"]["engineering"]
        self.assertEqual(engineering["reduction_pct"], 50)
        self.assertEqual(engineering["after"]["sessions"], 2)
        self.assertEqual(engineering["after"]["known_unaccepted"], 1)
        self.assertIsNone(engineering["after"]["tokens_per_accepted"])
        self.assertEqual(engineering["regressions"], dict(lost_acceptance=1, rework=1, retries=1, failed_reviews=1))
        self.assertNotIn("accepted_per_allowance_factor", engineering)

    def test_all_costs_including_rejected_and_opposing_safety_results(self):
        other = self.pair("b")
        other["before"].update(critical_misses=2, allowance_pct=2)
        other["after"].update(accepted=False, allowance_pct=2)
        self.task["after"].update(critical_misses=2, allowance_pct=1)
        self.study["pairs"].append(other)
        result = self.run_study()["by_class"]["research"]
        self.assertEqual(result["after"]["tokens_per_accepted"], 400)
        self.assertEqual(result["accepted_per_allowance_factor"], 2)
        self.assertEqual(result["regressions"]["critical_misses"], 1)
        self.assertEqual(result["after"]["critical_misses"], 2)
        other["after"].update(critical_misses=None, accepted=None)
        result = self.run_study()["by_class"]["research"]
        self.assertIsNone(result["accepted_per_allowance_factor"])
        self.assertIsNone(result["after"]["critical_misses"])
        self.assertEqual(result["after"]["missing_tasks"], dict(critical_misses=1, accepted=1))
        self.assertEqual(result["after"]["partial_review_counts"]["critical_misses"], 2)

    def test_missing_costs_are_not_estimated(self):
        p = self.root/self.task["before"]["sessions"][0]
        rows = list(map(json.loads, p.read_text().splitlines()))
        del rows[-1]["payload"]["info"]["total_token_usage"]["total_tokens"]
        p.write_text("".join(json.dumps(r)+"\n" for r in rows))
        del self.task["after"]["allowance_pct"]
        result = self.run_study()["by_class"]["research"]
        self.assertIsNone(result["reduction_pct"])
        self.assertIsNone(result["accepted_per_allowance_factor"])
        self.assertEqual(result["before"]["input_tokens"], 375)
        p.write_text(p.read_text()+'{"type":"event_msg","payload":{"type":"token_count","info":null}}\n')
        self.assertIsNone(self.run_study()["by_class"]["research"]["before"]["input_tokens"])

    def test_zero_reference_and_no_accounting_for_final_task(self):
        self.task["before"].update(sessions=[self.session("zero", 0)], accepted=False)
        report = self.run_study()["by_class"]["research"]
        self.assertIsNone(report["reduction_pct"])
        self.assertEqual(report["before"]["accepted_per_10pct"], 0)
        self.assertIsNone(report["accepted_per_allowance_factor"])
        after = self.root/self.task["after"]["sessions"][0]
        after.write_text(after.read_text()+'{"type":"event_msg","payload":{"type":"task_started"}}\n')
        self.assertIsNone(self.run_study()["by_class"]["research"]["after"]["total_tokens"])

    def test_ambiguous_identity_and_profile_drift(self):
        self.task["after"]["sessions"] = [self.session("new", 180, "2", "PRIVATE-other")]
        self.task.pop("matched")
        report = self.run_study()["by_class"]["research"]
        self.assertEqual(report["flags"], dict(cli_version_drift=1, model_drift=1, matching_unknown=1))
        p = self.root/self.task["after"]["sessions"][0]
        p.write_text("\n".join(p.read_text().splitlines()[1:])+"\n")
        report = self.run_study()["by_class"]["research"]
        self.assertEqual(report["after"]["missing_ids"], 1)
        self.assertEqual(report["after"]["missing_versions"], 1)
        self.assertIsNone(report["reduction_pct"])
        self.assertIsNone(report["accepted_per_allowance_factor"])

    def test_global_identity_and_content_reuse(self):
        b = self.pair("b")
        b["class"] = "engineering"
        self.study["pairs"].append(b)
        p = self.root/b["after"]["sessions"][0]
        p.write_text(p.read_text().replace("PRIVATE-b2", "PRIVATE-a1"))
        with self.assertRaisesRegex(ValueError, "duplicate session"):
            self.run_study()
        original = self.root/self.task["before"]["sessions"][0]
        original.write_text("\n".join(original.read_text().splitlines()[1:]))
        p.write_bytes(original.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate session"):
            self.run_study()
        b["after"]["sessions"] = [original.name]
        with self.assertRaisesRegex(ValueError, "duplicate session"):
            self.run_study()

    def test_bad_review_fields_and_identifiers(self):
        for field, value in (("allowance_pct",0), ("allowance_pct",float("nan")), ("accepted",1),
                             ("critical_misses",False), ("retries",-1), ("sessions",[]), ("typo",1)):
            study = deepcopy(self.study)
            study["pairs"][0]["after"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_study(study)
        self.study["pairs"].append(deepcopy(self.task))
        with self.assertRaisesRegex(ValueError, "duplicate task"):
            self.run_study()

    def test_conflicting_session_fields_and_malformed_inputs(self):
        path = self.root/self.task["before"]["sessions"][0]
        data = path.read_text()
        path.write_text(data.replace('"id":', '"session_id":"PRIVATE-aliased", "id":'))
        with self.assertRaisesRegex(ValueError, "multiple identities"):
            self.run_study()
        path.write_text(data.replace('"total_tokens":', '"total_tokens":100, "total_tokens":'))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.run_study()
        with self.assertRaisesRegex(ValueError, "outside the checkout"):
            evaluation.evaluate(Path(evaluation.__file__))

    def test_reject_reset_or_changed_session(self):
        before = self.root/self.task["before"]["sessions"][0]
        data = before.read_text()
        before.write_text(data+data.splitlines()[-1].replace("500", "100")+"\n")
        with self.assertRaisesRegex(ValueError, "decreasing"):
            self.run_study()
        before.write_text(data)
        read = evaluation.usage

        def change(path):
            reply = read(path)
            before.write_text(data+"{}\n")
            return reply

        with patch.object(evaluation, "usage", change), self.assertRaisesRegex(ValueError, "changed"):
            self.run_study()

    def test_cli_and_metrics_never_echo_private_data(self):
        log = self.root/"PRIVATE-log"
        self.document.write_text(json.dumps(self.study))
        with patch.dict(os.environ, EIEL_ASSIST_METRICS=str(log)):
            for expected in (0, 2):
                output = io.StringIO()
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    self.assertEqual(main(["--full","evaluate",str(self.document)]), expected)
                self.assertNotIn("PRIVATE", output.getvalue()+log.read_text())
                self.assertNotIn(str(self.root), output.getvalue()+log.read_text())
                if expected == 0:
                    self.assertEqual(len(json.loads(output.getvalue())["details"]), 1)
                (self.root/self.task["after"]["sessions"][0]).write_text('{"timestamp":"PRIVATE-bad-time"}\n')
        events = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([(e["action"],e["status"]) for e in events], [("evaluate","observed"),("evaluate","error")])
