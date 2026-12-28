"""Offline tests for selection, challenge ordering, source identity and public results."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.delay.matched.switch import run, audit


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parents = run.parents()

    def test_registered_selection(self):
        with (run.previous.DATA/"intake-main.csv").open() as left, (run.previous.DATA/"silent-main.csv").open() as right:
            eligible = [int(x["seed"]) for x,y in zip(csv.DictReader(left),csv.DictReader(right),strict=True)
                        if int(x["active"]) and int(y["active"]) and int(x["normal_active"])
                        and not int(y["normal_active"])]
        self.assertEqual(len(eligible),18)
        expected = [eligible[i] for i in (1,3,5,7,10,12,14,16)]
        self.assertEqual([(a,r["seed"]) for a,r in self.parents],
                         [(arm,s) for s in expected for arm in ("intake","silent")])

    def test_only_field_and_driver_change(self):
        for mode in run.base.study.MODES:
            old = run.base.sources("intake",mode).splitlines()
            new = run.sources(mode).splitlines()
            self.assertEqual(len(old),31)
            changed = []
            for x,y in zip(old,new,strict=True):
                self.assertEqual(x[64:],y[64:])
                if x!=y:
                    changed.append(y[66:].decode().split("/")[-1])
            self.assertEqual(sorted(changed),["field.hpp","study.cpp"])
        text = run.transform()
        self.assertLess(text.index("std::make_unique<Arena>(*z)"),text.index("if (b>=5) m->silent=!w.silent"))
        self.assertIn("if (b<5) supplement(*world,*m,out);",text)
        self.assertNotIn("clear_timing",text)

    def test_reject_wrong_labels_order_hashes_and_intervention(self):
        arm,p = self.parents[0]
        rows = []
        for b,branch in enumerate(run.BRANCHES):
            r = dict(zip(run.HEADER[:6],run.key(p,arm,b),strict=True))
            if b<5:
                r.update({k:p[branch+"_"+k] for k in run.a.MEASURES})
                r["state_sha256"] = p[branch+"_sha256"]
            else:
                r.update(dict.fromkeys(run.a.MEASURES,0),ticks=1,decisions=p["active"],state_sha256="a"*64)
            r["memory_sha256"] = "b"*64 if r["active"] else audit.EMPTY
            rows.append(r)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"cases.csv"

            def read(records):
                path.write_bytes(run.table(records,run.HEADER))
                return audit.read(path,[(arm,p)])

            self.assertEqual(read(rows),rows)
            for records in (rows[:-1], [*rows,rows[-1]], [*rows[:5],rows[6],rows[5]]):
                with self.assertRaises(ValueError):
                    read(records)
            for index,changes in ((0,{"state_sha256":"a"*64}),(5,{"challenge":arm}),
                                  (5,{"altered":1}),(6,{"field":p["seed"]}),
                                  (6,{"memory_sha256":"a"*64}),(5,{"ticks":14401})):
                altered = [dict(r) for r in rows]
                altered[index].update(changes)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    read(altered)


class Publication(unittest.TestCase):
    def test_independent_paired_outcomes(self):
        summary = audit.verify()
        main,alt = (audit.DATA/f"{mode}.csv" for mode in ("main","alt"))
        self.assertEqual(main.read_bytes(),alt.read_bytes())
        with main.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows),112)
        self.assertEqual(summary,json.loads((audit.DATA/"summary.json").read_bytes()))
        for arm in ("intake","silent"):
            for field in ("original","alternate"):
                selected = [r for r in rows if r["development"]==arm and
                            (r["seed"]==r["field"])==(field=="original") and
                            r["branch"] in ("normal","novel","switch","novelswitch")]
                self.assertEqual(len(selected),16)
                result = summary["outcomes"][arm][field]
                sets = []
                for label in ("unchanged","switched"):
                    stream = [r for r in selected if (r["challenge"]==arm)==(label=="unchanged")]
                    self.assertEqual([int(r["seed"]) for r in stream],summary["founders"])
                    sets.append({int(r["seed"]) for r in stream if int(r["active"])>0})
                    self.assertEqual(len(sets[-1]),result[label+"_survival"])
                    self.assertEqual([int(r["ticks"]) for r in stream],result[label+"_ticks"])
                self.assertEqual(sorted(sets[0]-sets[1]),result["losses"])
                self.assertEqual(sorted(sets[1]-sets[0]),result["rescues"])


if __name__=="__main__":
    unittest.main()
