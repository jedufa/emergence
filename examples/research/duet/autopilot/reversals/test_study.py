"""Small deterministic tests. No native measurements or live experiment inputs."""
import json
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reversals import study
from reversals.policy import GRID, select, classify, fields, summarize, ORDERS, CONTROLS


def grid(bits):
    return dict(zip(GRID, map(int, bits), strict=True))


def example_plan():
    return dict(index=3, starts=4, entrants=2, discovery_origins=[1],
                fields=fields(3), candidates=[], selected=[], schedule=[])


class Tests(unittest.TestCase):
    def test_select_by_founder_then_gap_then_earliest(self):
        grids = {8:grid("01010"), 7:grid("11010"), 4:grid("00000"), 2:grid("11100"),
                 9:grid("00111"), 6:grid("01111")}
        candidates, selected = select(grids)
        self.assertEqual([p["origin"] for p in candidates],[6,7,8,9])
        self.assertEqual([p["origin"] for p in selected],[6,7,8])
        self.assertEqual((selected[2]["short"], selected[2]["long"]),(256,320))
        self.assertEqual(candidates[3]["possible_pairs"],6)
        self.assertEqual((candidates[3]["short"],candidates[3]["long"]),(320,384))
        self.assertEqual(select(dict(reversed(list(grids.items())))),(candidates,selected))

    def test_bad_grid_and_empty(self):
        for bad in [{256:0}, {**grid("11111"),256:513}, {**grid("11111"),512:-1}]:
            with self.assertRaises(ValueError):
                select({1:bad})
        self.assertEqual(select({}),([],[]))
        self.assertEqual(select({1:grid("11100")}),([],[]))

    def test_disjoint_assignments(self):
        self.assertEqual(len({f for i in range(10) for f in fields(i)}),80)
        for i in (-1,999999):
            with self.assertRaises(ValueError):
                fields(i)

    def test_all_order_control_combinations(self):
        rows = []
        for i,s,a,b in product([0,2], repeat=4):
            c,k = classify(i,s,a,b)
            rows.append(dict(intact=i,sustained=s,control=c,order=k,ticks=4,decisions=8))
        summary = summarize(rows)
        self.assertEqual(summary["intact_failures"],8)
        self.assertEqual(summary["sustained_survivals"],8)
        self.assertEqual(summary["matched_reversal_rate"],"1/4")
        self.assertEqual(summary["all"]["ties"],8)
        self.assertEqual(summary["challenge_world_ticks"],64)
        for group in CONTROLS:
            for outcome in ORDERS:
                self.assertEqual(summary["by_control"][group][outcome],1)
        self.assertEqual(classify(1,0,0,1),("matched","reversal"))
        self.assertEqual(classify(0,0,1,0),("intact_failure","short_only"))
        self.assertIsNone(summarize(rows[:4])["matched_reversal_rate"])

    def test_release_prefix(self):
        pair = dict(origin=7,short=320,long=384)
        values = {t:dict(end=int(t in [0,384]), frames=[1,2,3,4,5],release=9,ticks=1000,decisions=2000)
                  for t in (0,320,384,14400)}
        values[320]["frames"][2] = 77  # after the shorter pulse
        self.assertEqual(study.row(pair,17,values)["order"],"reversal")
        values[384]["frames"][2] = 77  # at the longer release
        with self.assertRaisesRegex(ValueError,"diverged"):
            study.row(pair,17,values)

    def test_empty_study_complete_resume_and_read_only_audit(self):
        plan = example_plan()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp, \
                patch.object(study,"prepare",return_value=(plan,{})), \
                patch.object(study,"compile_exe",side_effect=AssertionError), patch("builtins.print"):
            out = Path(tmp)/"retry"/"X"
            args = (None,None,out,3)
            study.run(*args,plan_only=True)
            self.assertFalse((out/"report.json").exists())
            result = study.run(*args)
            self.assertEqual(result["status"],"no_original_reversal")
            self.assertEqual(result["executions"],0)
            self.assertEqual(result,study.run(*args))
            self.assertEqual(result,study.run(*args,audit=True))
            self.assertEqual(json.loads((out/"report.json").read_bytes()),result)
            with self.assertRaisesRegex(ValueError,"reused field block"):
                study.run(None,None,out.parent/"Y",3)
            (out/"fields.csv").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError,"differs"):
                study.run(*args,audit=True)

    def test_resume_after_one_abandoned_pulse(self):
        plan = example_plan()
        candidates, selected = select({1:grid("01000")})
        plan.update(candidates=candidates, selected=selected,
                    schedule=[[1,f,t] for f in plan["fields"] for t in (0,14400,256,320)])
        calls = []

        class FakeMeter:
            def __init__(self, exe, seed):
                self.start = {"seed":seed}
            def __enter__(self):
                return self
            def close(self):
                pass
            def measure(self, f, t):
                calls.append((f,t))
                if len(calls) == 3:
                    raise RuntimeError("interrupted pulse")
                return dict(end=int(t in (0,320)),frames=[1,2,3,4,5],release=4,ticks=7,decisions=48)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp, \
                patch.object(study,"prepare",return_value=(plan,{1:{"seed":1}})), \
                patch.object(study,"compile_exe",return_value="test"), patch.object(study,"Meter",FakeMeter), \
                patch.object(study,"details",side_effect=lambda raw, *_:raw), patch("builtins.print"):
            out = Path(tmp)/"retry"/"X"
            args = (None,None,out,3)
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                study.run(*args)
            self.assertEqual(len(list((out/"records").glob("*.z"))),2)
            result = study.run(*args)
            self.assertEqual(len(calls),33)
            self.assertEqual(calls.count((plan["fields"][0],0)),1)
            self.assertEqual(result["executions"],32)
            self.assertEqual(result["matched_reversal_rate"],"8/8")
            self.assertEqual(study.run(*args,audit=True),result)
            self.assertEqual(len(calls),33)
            item = next((out/"records").glob("*.z"))
            item.unlink()
            with self.assertRaisesRegex(ValueError,"missing observation"):
                study.run(*args,audit=True)
            self.assertFalse(item.exists())

    def test_missing_field_not_summarized(self):
        p = example_plan()
        p["selected"] = [dict(origin=42)]
        with self.assertRaisesRegex(ValueError,"incomplete"):
            study.report_for(p,[])


if __name__ == "__main__":
    unittest.main()
