"""Synthetic timing and output identifiers exercise rendering, never performance."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from final import bench
from final.review import scorecard


class Review(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        args=SimpleNamespace(variants=["four","vector","frame"], finalists=2,
                             repeats=2, budgets=[768,1536], screen_only=False, confirm=True,
                             fresh_baseline=True)
        report=bench.Report(Path(tmp.name),args)
        report.data.update(gpu={"name":"Synthetic","memory.total":6144},options=vars(args))
        def trial(label,name,cap,cases,k,oracle=None,pinned=None):
            phase=label.split("-")[0]
            t = {"all":12,"four":10,"vector":11,"frame":9,"baseline":100}[name]
            if cap==1536:
                t-=1
            q = dict(label=label,variant=name,budget_mib=cap,seconds=t,executed_ticks=1200,
                     plan_sha256=phase,output_sha256=pinned or phase, k=k,width=len(cases),
                     executed_tps=1200/t,logical_tps=2400/t,peak_explicit_bytes=1024,physical_dev_tps=180)
            if name in args.variants:
                q["stream"]=dict(development_blocks_per_sm={"four":4,"vector":3,"frame":2}[name])
            report.data["measurements"].append(q)
            return b"fixture",q
        bench.experiment(trial,report,args)
        bench.confirm(trial,report,args)
        self.data=report.data
        self.data["status"]="complete"

    def test_summary(self):
        text = scorecard.render(self.data)
        self.assertIn("8,192 pinned results",text)
        self.assertIn("8,190 independent results",text)
        self.assertIn("met the requirement",text)
        self.assertEqual(self.data["finalists"],["frame","four","vector"])
        self.assertIn("12.500×",text)
        self.assertTrue(self.data["assessment"]["faster_every_pair"])

    def test_reject(self):
        m = next(m for m in self.data["measurements"] if m["label"].startswith("full-r1-four-"))
        for key,bad in [("output_sha256","invalid"),("executed_ticks",0),("seconds",10.01)]:
            old=m[key]
            m[key]=bad
            with self.assertRaises(ValueError):
                scorecard.render(self.data)
            m[key]=old
        self.data["status"]="failed_or_deferred"
        with self.assertRaises(ValueError):
            scorecard.render(self.data)


if __name__=="__main__":
    unittest.main()
