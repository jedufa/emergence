"""Synthetic audits for the inherited-policy screen."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.assembly import analyze as a, run as r


def pair(name):
    """Two aggregate intervals with a surviving population and no edits."""
    records = []
    for part in (1,2):
        data = dict(rule=name, state=str(part)*64, prefix="1"*64, seed=13, arm="independent",
                    phase="source", part=part, start=2400*(part-1), duration=2400, ticks=2400,
                    checked=614400, decisions=614400, births=2400, breeders=200, active=256,
                    zero_width=256, rich=8, adjacent=11, rest=13, eligible=13, mutual=13,
                    first_birth=13, spent=256, first_grand=35, two=2400*part-20,
                    grand=2400*part-10, first_rest=13 if part==1 else 2401,
                    first_two=50 if part==1 else 2401, rest_two=2400 if part==2 else 2380,
                    resting=2400, first_closed=2430 if part==2 else 0,
                    closed_two=2380 if part==2 else 0)
        records.append([str(data.get(field,0)) for field in r.HEADER])
    return records


def change(row,**changes):
    for k,value in changes.items():
        row[r.HEADER.index(k)] = str(value)


class InheritanceChecks(unittest.TestCase):
    def test_counts_survival_and_postclosure(self):
        for name in r.ARMS:
            with self.subTest(name=name):
                v = a.validate(13,name,pair(name))
                self.assertEqual((v["closed_two"],v["later_births"],v["later_breeders"]),(2380,2400,200))
                self.assertEqual(v["elapsed"],4800)

    def test_founders_and_mosaics_are_distinct(self):
        for arm,field in (("founder","novel"),("founder","rest_novel"),
                          ("whole","mosaic"),("linked","mosaic")):
            with self.subTest(arm=arm,field=field):
                rows=pair(arm)
                change(rows[0],**{field:1})
                with self.assertRaises(ValueError):
                    a.validate(13,arm,rows)
        rows=pair("mix")
        change(rows[0],mosaic=2,novel=3)
        self.assertEqual(a.validate(13,"mix",rows)["mosaic"],2)

    def test_no_leakage_across_edit_schedules(self):
        expected = {"founder":("",""), "whole":("",""), "mix":("",""), "linked":("nm","nm"),
                    "full":("nm","nm"), "early":("nm",""), "late":("","nm"),
                    "native":("n","n"), "memory":("m","m")}
        for arm,parts in expected.items():
            for i,letters in enumerate(parts):
                for key,field in (("n","policy_hits"),("n","trait_hits"),("m","up_attempts")):
                    with self.subTest(arm=arm,i=i,field=field):
                        rows=pair(arm)
                        change(rows[i],**{field:1})
                        if key in letters:
                            a.validate(13,arm,rows)
                        else:
                            with self.assertRaises(ValueError):
                                a.validate(13,arm,rows)

    def test_components_and_mirror(self):
        for arm,key in (("mirror","novel"),("mirror","policy_hits"),("mirror","mosaic"),
                        ("policy","trait_hits"),("trait","policy_hits"),("trait","point_changes")):
            with self.subTest(arm=arm,key=key):
                rows=pair(arm)
                change(rows[0],**{key:1})
                with self.assertRaises(ValueError):
                    a.validate(13,arm,rows)
        for arm,key in (("policy","policy_hits"),("trait","trait_hits")):
            rows=pair(arm)
            change(rows[0],**{key:1})
            self.assertEqual(a.validate(13,arm,rows)[key],1)

    def test_supplement_and_chance(self):
        seeds=list(range(24))
        cases={(s,arm):dict.fromkeys(("alive4800","closed_two","first_rest","first_two","alive2400"),
                                   int(arm=="policy" or (arm=="mirror" and s<3)))
               for arm in r.ALL for s in seeds}
        effects=list(a.effects(cases,seeds,pairs=a.SUPPLEMENT))
        self.assertEqual(len(effects),8)
        self.assertEqual(effects[0]["adjusted"],16/2**24)
        chance=list(a.chance(cases,seeds))
        self.assertEqual((chance[0]["mirror_only"],chance[0]["neither"]),(3,21))

    def test_survival_requires_ordinary_generations(self):
        for values in (dict(first_closed=0,closed_two=0),dict(first_closed=2401),
                       dict(breeders=1),dict(rest_two=2399)):
            with self.subTest(values=values):
                rows=pair("full")
                change(rows[1],**values)
                with self.assertRaises(ValueError):
                    a.validate(13,"full",rows)

    def test_matching_closure_states_and_founder_choices(self):
        raw={arm:pair(arm) for arm in r.ARMS}
        a.check_matched(raw)
        for arm,key in (("late","state"),("early","prefix"),("founder","first_birth")):
            with self.subTest(arm=arm):
                change(raw[arm][0],**{key:"3"*64})
                with self.assertRaises(ValueError):
                    a.check_matched(raw)
                raw[arm]=pair(arm)

    def test_order_and_truncation(self):
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/"panel.csv"
            rows=sum([pair(name) for name in r.ARMS],[])
            for bad in (rows[:-1], rows+[rows[-1]], rows[2:]+rows[:2]):
                with path.open("w",newline="") as out:
                    writer=csv.writer(out)
                    writer.writerows([r.HEADER,*bad])
                with self.assertRaises(ValueError):
                    a.read(path,[13])

    def test_effects_are_binary_paired_and_corrected(self):
        seeds=list(range(24))
        cases={(s,arm):dict(alive4800=int(arm=="mix"),closed_two=99*int(arm=="whole"))
               for arm in r.ARMS for s in seeds}
        scores=list(a.effects(cases,seeds))
        self.assertEqual(len(scores),20)
        self.assertEqual((scores[0]["wins"],scores[0]["losses"],scores[0]["ties"]),(24,0,0))
        self.assertEqual(scores[0]["adjusted"],40/2**24)
        self.assertEqual(scores[1]["p"],1)
        self.assertEqual(scores[2]["passed"],0)
        self.assertEqual(scores[2]["mean_difference"],-1)
        self.assertEqual(scores[3]["passed"],1)
        self.assertEqual(scores[3]["mean_difference"],1)

    def test_previous_panel_projection(self):
        with self.assertRaisesRegex(ValueError,"opening replay"):
            r.compare_prior(pair("full"))


if __name__=="__main__":
    unittest.main()
