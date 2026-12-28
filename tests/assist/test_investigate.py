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
        self.assertEqual(checked,["matched","readings","balance","signal","switch","routes","forecast","archive","memory"])
        value = call("investigate","delay")
        self.assertEqual(value["groups"]["intake_delay"]["survived"],22)
        self.assertEqual(value["groups"]["energy_delay"]["survived"],0)
        self.assertEqual(value["no_edit_triads"],134)
        self.assertEqual(value["tests"]["interaction_vs_sham"]["histogram"],
                         {"-2":0,"-1":2,"0":78,"1":16,"2":0})

    def test_reference_archive_offline_and_supplied_comparison(self):
        from examples.research.duet.experience.cuda import backend
        def read(*words):
            cmd = parser().parse_args(["--full","investigate","archive",*map(str,words)])
            return cmd.handler(cmd)
        original = read()
        self.assertEqual((original["cases"],original["columns"],original["founders"]),(18,43,4))
        self.assertEqual(original["comparison"],"none")
        self.assertEqual(original["native_prefix_checks_requiring_replay"],5)
        rows = [r["row"].replace(" ",",").encode("ascii")+b"\n" for r in original["counters"]]
        dest = self.root/"compare.csv"
        dest.write_bytes(backend.HEADER+b"".join(rows))
        result = read("--results",dest)
        self.assertTrue(result["ok"])
        self.assertEqual(result["comparison"],"exact")
        self.assertEqual(result["supplied_sha256"],original["ordered_csv_sha256"])
        bad = rows.copy()
        head, last = bad[0].rsplit(b",",1)
        bad[0] = head+b","+str(int(last)^1).encode()+b"\n"
        dest.write_bytes(backend.HEADER+b"".join(bad))
        changed = read("--results",dest)
        self.assertFalse(changed["ok"])
        self.assertEqual(changed["mismatched_rows"],[1])
        for variant in (rows[:17], rows[::-1], [rows[1],*rows[1:]], rows+[rows[0]]):
            dest.write_bytes(backend.HEADER+b"".join(variant))
            with self.assertRaises(ValueError):
                read("--results",dest)

    def test_opportunities_include_early_losses(self):
        ns = parser().parse_args(["investigate","delay","--opportunities"])
        panels = ns.handler(ns)["groups"]
        self.assertEqual(len(panels),6)
        for tag,group in panels.items():
            totals = group["totals"]
            self.assertEqual(group["assigned"],96)
            self.assertEqual(totals["opportunities"],0 if tag.endswith("_ordinary") else 2*totals["births"])
            if not tag.endswith("_delay"):
                self.assertEqual(totals["timing"],0)
        self.assertEqual(panels["intake_delay"]["totals"]["eligible"],132583)
        self.assertEqual(panels["energy_delay"]["totals"]["eligible"],55090)

    def test_intervention_views_keep_exceptions_and_denominators(self):
        def read(*words):
            cmd = parser().parse_args(words)
            return cmd.handler(cmd)
        for study in ("readings", "balance"):
            compact = read("investigate",study)
            full = read("--full","investigate",study)
            self.assertEqual(full["sha256"]["main.csv"], compact["main_sha256"])
            self.assertEqual(full["scope"],compact["scope"])
        rates = read("investigate","readings")
        self.assertEqual(rates["focal"]["outcomes"]["flat_3"], [[0,5,0]]*3)
        self.assertEqual(rates["earlier"]["outcomes"]["usual_2"], [[0,1,0]]*3)
        self.assertEqual(rates["matched"]["outcomes"]["flat_2"][1], [6,0,1])
        self.assertEqual(rates["matched"]["outcomes"]["usual_2"][1], [20,1,0])
        balance = read("investigate","balance")
        self.assertEqual(balance["branches"],72)
        a, b, sham = balance["cases"]
        self.assertEqual(a["outcomes"]["384_pooled"]["intact"], [[467,14400],[0,2485]])
        self.assertEqual(b["outcomes"]["384_pooled"]["flat"], [[0,665],[0,873]])
        for row in sham["outcomes"].values():
            self.assertEqual(row["intact"],row["flat"])

    def test_signal_view_keeps_all_paired_counts_and_uncertainty(self):
        short = parser().parse_args(["investigate","signal"])
        long = parser().parse_args(["--full","investigate","signal"])
        result, detail = short.handler(short), long.handler(long)
        primary = result["primary"]
        self.assertEqual(primary, detail["primary"])
        self.assertEqual(sum(primary[k] for k in ("both","neither","silent_only","intake_only")),128)
        self.assertEqual(result["pairs_sha256"], detail["sha256"]["pairs.csv"])
        self.assertEqual(len(primary["conservative_95_pp"]),2)
        self.assertEqual(result["arms"]["intake"]["exceptions"],
                         [1707229982,1707772828,1708410082,1708563495])
        self.assertEqual(result["arms"]["intake"]["both_flat_losses"],16)
        for key in ("intake", "silent"):
            arm = result["arms"][key]
            self.assertEqual(arm["entered"]+arm["early_losses"],128)
            self.assertEqual(primary["both"]+primary[key+"_only"],arm["survived"])

    def test_forecast_does_not_hide_primary_errors(self):
        def read(*words):
            cmd = parser().parse_args(words)
            return cmd.handler(cmd)
        summary = read("investigate","forecast")
        detailed = read("--full","investigate","forecast")
        self.assertEqual(len(detailed["rows"]),128)
        self.assertEqual(summary["comparisons"]["equal_rule"], detailed["comparisons"]["equal_rule"])
        for name,result in detailed["comparisons"].items():
            self.assertEqual(len(result["misses"]),result["fn"])
            self.assertEqual(len(result["false_alarms"]),result["fp"])
            self.assertEqual(summary["comparisons"][name]["errors"],result["fn"]+result["fp"])

    def test_missing_staging_stops_before_capture_or_launch(self):
        missing = self.root/"absent"
        missing.mkdir()
        (missing/"pilot.py").touch()
        capture = self.root/"not-created"
        with patch.object(investigate,"AUTOPILOT",missing), patch.object(investigate.subprocess,"run") as process:
            with self.assertRaisesRegex(ValueError,"prepare.py"):
                self.command()
            args = parser().parse_args(["benchmark","--science","--birth-root",str(self.root),
                                        "--capture",str(capture)])
            with self.assertRaisesRegex(ValueError,"prepare.py"):
                args.handler(args)
            process.assert_not_called()
            self.assertFalse(capture.exists())
            process.return_value.returncode = 1
            process.return_value.stderr = b"private input"
            with self.assertRaisesRegex(ValueError,"staging failed"):
                investigate.prepare_birth(stage=True)
            self.assertEqual(process.call_args.args[0][-1],"prepare.py")
            with patch.object(investigate,"prepare_birth"),self.assertRaises(ValueError) as caught:
                investigate._native("-m","inquiry.paths",self.root)
            self.assertNotIn("private input",str(caught.exception))
