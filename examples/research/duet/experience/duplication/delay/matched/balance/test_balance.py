"""Small independent checks on the two challenge changes. No simulation."""
from pathlib import Path
import csv
import shutil
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.delay.matched.balance import audit, study


class Structure(unittest.TestCase):
    def test_grid(self):
        parents = study.parents()
        self.assertEqual([r["seed"] for r in parents],[1667406903,1647111814,1668221172])
        self.assertEqual(len(set(study.BRANCHES)),24)
        self.assertEqual(set(study.BRANCHES), set(study.GRID))
        for probe, label in zip(study.BRANCHES[:5],study.a.BRANCHES,strict=True):
            f,r,p,s = probe
            self.assertEqual((r,p,audit.OLD[f,study.SCORES[s]]),(384,0,label))
        self.assertRaisesRegex(ValueError,"private",audit.verify,audit.DATA,True)

    def test_sham_and_billing_controls(self):
        parent = dict(arm="sham",seed=3,active=1)
        row = dict(seed=3, field=3, risk=144, pooled=1, score="intact", active=1,ticks=14400,
                   decisions=30000,births=11,paid=2,exposure=3,extra=1,altered=0,
                   state_sha256="b"*64,memory_sha256="a"*64)
        audit.validate(row,parent,row)
        for change in (dict(active=512,births=0),dict(altered=1),dict(paid=8),dict(ticks=0),dict(state_sha256="c"*64),
                       dict(active=0),dict(extra=28),dict(memory_sha256="nonsense")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.validate(dict(row,score="flat",**change),parent,row)


class Results(unittest.TestCase):
    def test_reconstruct_endpoints(self):
        result = audit.verify()
        self.assertEqual(result["branches"],72)
        with (audit.DATA/"alt.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for case in result["cases"]:
            seed = case["seed"]
            for config, outcomes in case["outcomes"].items():
                risk,billing = config.split("_")
                for score, pair in outcomes.items():
                    endpoints = []
                    for field in (seed,case["field"]):
                        one, = [r for r in rows if (int(r["seed"]),int(r["field"]),r["risk"],
                                r["pooled"]=="1",r["score"])==(seed,field,risk,billing=="pooled",score)]
                        endpoints.append([int(one["active"]),int(one["ticks"])])
                    self.assertEqual(endpoints,pair)
        self.assertEqual(result["cases"][0]["outcomes"]["384_individual"]["intact"],[[0,2504],[0,1749]])

    def test_edited_or_reordered_evidence(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)/"data"
            shutil.copytree(audit.DATA, folder)
            for name in ("main.csv","alt.csv","identity.json","summary.json"):
                path = folder/name
                old = path.read_bytes()
                if name.endswith(".csv"):
                    header, first, second, rest = old.split(b"\n",3)
                    path.write_bytes(b"\n".join((header,second,first,rest)))
                else:
                    path.write_bytes(old+b" ")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    audit.verify(folder)
                path.write_bytes(old)


if __name__=="__main__":
    unittest.main()
