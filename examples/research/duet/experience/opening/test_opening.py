"""Synthetic negative controls for the screen, pedigrees and permanent rule."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from examples.research.duet.experience.opening import (
    analyze as short, closure, follow, local, long_analysis as obs, replay, run,
)


def extinct(study=follow,name="P0"):
    arm,level = study.config(name)
    rows = []
    for phase,i in follow.SPEC:
        v = dict.fromkeys(study.HEADER,0)
        v.update(prefix="a"*64,spent=256,seed=1,arm=arm,phase=phase,part=i,start=512)
        v[study.HEADER[-len(run.STANDARD)]]=level
        if not rows:
            v.update(start=0,ticks=512,decisions=256*512,checked=256*512)
        rows.append([str(v[k]) for k in study.HEADER])
    return rows


def pedigree(ancestors,**changes):
    v = dict.fromkeys(follow.ROOTS,0)
    v.update(any=len(ancestors),active=256,height=1,births=1,gather_parents=0)
    for i,letter in enumerate("abcd"):
        v["u"+letter]=sum(1<<(uid-1-64*i) for uid in ancestors if 64*i<uid<=64*(i+1))
    v.update(changes)
    return v


class OpeningTest(unittest.TestCase):
    def test_dead_histories(self):
        for study in (follow,local):
            for name in study.ARMS:
                rows = extinct(study,name)
                t = obs.validate(1,name,rows,study=study)
                self.assertFalse(any(v["active"] for v in t.values()))
                with self.assertRaises(ValueError):
                    obs.validate(1,name,rows[:-1],study=study)
                rows[-1][study.HEADER.index("active")]="1"
                with self.assertRaises(ValueError):
                    obs.validate(1,name,rows,study=study)

    def test_restriction_inactive_until_score_change(self):
        t = obs.validate(1,"P0",extinct())
        t["hard",1]["checks"]=3
        self.assertTrue(all(not v["first_different_window"] for v in obs.restrictions(1,"P0",t)))
        t["short",3]["active"]=1
        with self.assertRaises(ValueError):
            list(obs.restrictions(1,"P0",t))
        t["short",4]["altered"]=2
        with self.assertRaises(ValueError):
            list(obs.restrictions(1,"P0",t))
        t["short",1]["altered"]=1
        row = next(obs.restrictions(1,"P0",t))
        self.assertEqual((row["changed_scores"],row["first_different_window"]),(3,3))

    def test_closure_matches_full_history_if_already_extinct(self):
        records = []
        for study,name in ((local,"K4"),(follow,"P2400")):
            t = obs.validate(1,name,extinct(study,name),study=study)
            records.append((1,name,"a"*64,t))
        closure.matched(*records)
        cases = {record[:2]:closure.report(*record) for record in records}
        effects = list(closure.effects(cases,[1]))
        self.assertEqual(len(effects),5)
        self.assertTrue(all(v["ties"]==1 for v in effects))
        records[1][-1]["short",1]["births"]=1
        with self.assertRaises(ValueError):
            closure.matched(*records)
        cases[1,"P2400"]["alive57600"]=1
        cases[1,"K4"]["births"]=100
        results = list(closure.effects(cases,[1]))
        self.assertEqual(results[0]["wins"],1)
        self.assertEqual(results[2]["wins"],1)

    def test_premature_funnel_and_missing_fee(self):
        rows = extinct()
        raw = [v[:1+len(run.DIAG)]+v[-len(run.STANDARD):] for v in rows[:2]]
        short.validate(1,"own128",0,raw)
        for key in ("first_gathers","with_gather","rest","eligible","mutual","first_birth",
                    "parent_fees","gathering","unavailable","checked","grand","first_grand"):
            bad = [row[:] for row in raw]
            if key=="unavailable":
                bad[1][0]="f"*64
            else:
                bad[0][run.HEADER.index(key)]="1"
            with self.subTest(key=key),self.assertRaises(ValueError):
                short.validate(1,"own128",0,bad)

    def test_both_actions_and_admissions(self):
        v = dict.fromkeys(local.HEADER,0)
        v.update(with_gather=17,adjacent=17,rich=16,spent=256,gathers=2,ready2=2,potential=1)
        local.check_local(v,v,1)
        with self.assertRaises(ValueError):
            local.check_local(v,v,4)
        v.update(first_allowed=17,first_birth=17,first_gathers=2,eligible=17,mutual=17,
                 gathering=1,parent2=2,gather_parents=2,admitted=1,mutual_gather=1)
        local.check_local(v,v,2)
        with self.assertRaises(ValueError):
            local.check_local(v,v,1)
        v.update(first_allowed=0,admitted=0)
        with self.assertRaises(ValueError):
            local.check_local(v,v,2)

    def test_novel_ancestors_and_gather_ancestry(self):
        old = pedigree([1,60,65,256],ia=1,all=1,via=256,gather_parents=1)
        v = pedigree([1,256],ia=1,all=1,via=256)
        obs.check_ancestry(v,old,True)
        for change in (dict(ua=2,ia=2),dict(ia=0,all=0),dict(via=255),dict(ud=2**64),
                       dict(height=3),dict(any=4)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                obs.check_ancestry(dict(v,**change),old,True)
        with self.assertRaises(ValueError):
            obs.check_ancestry(v,old,False)

    def test_independent_lifecycle_reconstruction(self):
        v = pedigree(range(2,257),start=0,ticks=1)
        t = {("source",1):v}
        death = replay.EVENT.pack(0,1<<48,1,0,0,1,0,1,0)
        birth = replay.EVENT.pack(0,2<<48,257,2,3,2,0,1,0)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"events"
            def check(data):
                path.write_bytes(data)
                ledger = [None,[None,None,2,None,sha256(data).hexdigest()]]
                replay.ancestry(path,t,ledger,{})
            check(death+birth)
            data = death+birth
            record = [None,[None,None,2,None,sha256(data).hexdigest()]]
            families = replay.family.trace(Path(work),t,record,{},events=path)
            self.assertEqual(families[1]["at2400"],0)
            self.assertEqual(families[2]["at2400"],2)
            self.assertEqual(families[2]["children"],1)
            self.assertEqual(families[257]["at2400"],1)
            with self.assertRaises((ValueError,KeyError)):
                check(birth+death)
            v["ua"]|=1
            with self.assertRaises(ValueError):
                check(death+birth)
            with self.assertRaises(ValueError):
                replay.family.trace(Path(work),t,record,{},events=path)

    def test_prespecified_selection_and_family_sizes(self):
        seeds = [107,101,109]
        for study,count in ((follow,12),(local,21)):
            cases = {(s,n):dict(alive4800=0,alive57600=0,alive72000=0,short=0,third=0)
                     for s in seeds for n in study.ARMS}
            effects = list((obs if study is follow else local).effects(cases,seeds))
            self.assertEqual(len(effects),count)
            self.assertTrue(all(v["ties"]==3 and v["adjusted"]==1 for v in effects))
            if study is follow:
                cases[107,"S2400"]["alive72000"]=23
                cases[109,"P2400"]["alive57600"]=2
                self.assertEqual(obs.select(cases,seeds),(107,"S2400"))
                cases[109,"P2400"]["alive72000"]=2
                self.assertEqual(obs.select(cases,seeds),(109,"P2400"))
            else:
                cases[109,"K1"]["alive57600"]=1
                for s in seeds:
                    cases[s,"K2"]["alive72000"]=3
                want = min(seeds,key=lambda s:sha256(str(s).encode()).hexdigest())
                self.assertEqual(local.select(cases,seeds),(want,"K2"))


if __name__=="__main__":
    unittest.main()
