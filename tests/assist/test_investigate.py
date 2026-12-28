"""Read the published historical example without launching a simulation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import investigate, parser


class Investigator(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        study = investigate.AUTOPILOT/"fieldwork/history"
        self.paths = json.loads((study/"paths.json").read_bytes())
        release = json.loads((study/"release.json").read_bytes())
        self.case = dict(release["ranked"][0])
        self.case.update(event={k:self.case[k] for k in ("uid","tick","a","b")}, ref="fixture",
                         headline="fixture", next="question", limits=["retained warning"])
        self.paths["cases"] = self.paths["cases"][:1]
        data = json.dumps(dict(historical=True,summary=release["summary"],cases=[self.case])).encode()
        (self.root/"report.json").write_bytes(data)
        self.paths["report_sha256"] = hashlib.sha256(data).hexdigest()

    def command(self, *args):
        ns = parser().parse_args(["investigate","birth",str(self.root), *args])
        return ns.handler(ns)

    def test_keeps_controls_and_nonreplication(self):
        with patch.object(investigate,"_native",return_value=self.paths) as native:
            result = self.command()
            self.assertEqual(native.call_count,1)
            self.assertEqual(native.call_args.args[0:2],("-m","inquiry.paths"))
        first = result["cases"][0]
        self.assertEqual(first["child"],174285)
        self.assertEqual(first["endpoints"]["escrow"],453)
        self.assertEqual(first["fields"]["all_six_match"],0)
        self.assertEqual(first["limits"],["retained warning"])
        self.assertEqual(first["stored_readings"],{"tested":4,"switched":0})
        ex = first["exclusions"][1]
        self.assertEqual([ex[k] for k in ("tick","edited","control","eligible")],[2248,512,0,0])

    def test_wrong_report_or_missing_path_rejected(self):
        with self.assertRaisesRegex(ValueError,"membership"):
            investigate.birth_summary(self.root,dict(self.paths,cases=[]))
        with self.assertRaisesRegex(ValueError,"unknown"):
            investigate.birth_summary(self.root,self.paths,(1,99))
        (self.root/"report.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"changed"):
            investigate.birth_summary(self.root,self.paths)

    def test_explicit_cpu_run_cannot_clobber_evidence(self):
        with patch.object(investigate,"_native") as native:
            for args in (["--replay"], ["--from-survey","example"], ["--index","1"]):
                with self.assertRaises(ValueError):
                    self.command(*args)
            native.assert_not_called()

    def test_selects_first_hit_and_exposes_later_hit_keys(self):
        report = json.loads((self.root/"report.json").read_bytes())
        def make_case(uid,hit=True):
            return dict(self.case, event=dict(self.case["event"],uid=uid),hit=hit)
        report["cases"] = [make_case(98,False),self.case,make_case(99)]
        data = json.dumps(report).encode()
        (self.root/"report.json").write_bytes(data)
        paths = dict(self.paths, report_sha256=hashlib.sha256(data).hexdigest(),
                     cases=self.paths["cases"]+[dict(self.paths["cases"][0],uid=99)])
        view = investigate.birth_summary(self.root, paths)
        self.assertEqual(view["cases"][0]["child"],174285)
        self.assertEqual(view["other_hits"],[(2297014846,99)])
        selected = investigate.birth_summary(self.root, paths,(2297014846,98))
        self.assertNotIn("fields", selected["cases"][0])

    def test_matched_review(self):
        from tools.assist.benchmark import science_tasks
        def call(*args):
            ns = parser().parse_args(list(map(str, args)))
            return ns.handler(ns)
        checked = []
        def check(task, before, result, passed, *_):
            self.assertTrue(passed)
            self.assertTrue(before and result)
            checked.append(task)
        science_tasks(call,check,None)
        self.assertEqual(checked,["matched","memory"])
        value = call("investigate","delay")
        self.assertEqual(value["groups"]["intake_delay"]["survived"],22)
        self.assertEqual(value["groups"]["energy_delay"]["survived"],0)
        self.assertEqual(value["no_edit_triads"],134)
        self.assertEqual(value["tests"]["interaction_vs_sham"]["histogram"],
                         {"-2":0,"-1":2,"0":78,"1":16,"2":0})
