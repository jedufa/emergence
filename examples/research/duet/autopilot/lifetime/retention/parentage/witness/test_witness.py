"""Public checks use the repository archive, synthetic examples and aggregate counts."""
import json
from pathlib import Path
import tempfile
import unittest

from . import controller as c, family, run, sensors
from .native import HERE, digest, private_work, validate_work


class Summary(unittest.TestCase):
    def test_existing_sources(self):
        report = json.loads((HERE/'summary.json').read_bytes())
        self.assertEqual(report['plan_sha256'],digest((HERE/'PLAN.md').read_bytes()))
        self.assertEqual(report['archive_sha256'],digest(c.r.source.SOURCE.read_bytes()))
        self.assertRegex(report['evidence_sha256'],r'^[0-9a-f]{64}$')
        old = run.prior()
        self.assertEqual(report['common_updates'],old['delay'])
        self.assertEqual(report['adjacent']['hit'],old['probes'])
        self.assertEqual(report['settlement']['births'],old['births'])
        self.assertEqual(report['settlement']['alternative_births'],old['others'])
        self.assertEqual(report['exchange']['reciprocal'],bool(old['fifth']))

    def test_aggregate_schema(self):
        report = json.loads((HERE/'summary.json').read_bytes())
        def check_item(x):
            if isinstance(x,dict):
                for v in x.values():
                    check_item(v)
            else:
                self.assertIsInstance(x,int)
        for k,v in report.items():
            if k!='protocol' and not k.endswith('_sha256'):
                check_item(v)
        self.assertEqual(sum(report['shifts'].values()),33)
        self.assertEqual(sum(report['unit_shifts'].values()),2)
        self.assertEqual(sum(report['adjacent'].values()),62)
        self.assertEqual(report['ordinary']['computed'],7*report['unique_decisions'])
        self.assertEqual(report['ordinary']['raw_inputs'],16*report['unique_decisions'])
        self.assertEqual(report['feedback']['longest_equal_at_limit'],207)

    def test_private_work(self):
        with self.assertRaises(ValueError):
            private_work(HERE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.assertEqual(private_work(root,empty=True),root)
            (root/'link').symlink_to(HERE,target_is_directory=True)
            with self.assertRaises(ValueError):
                private_work(root/'link')
            with self.assertRaises(ValueError):
                private_work(root,empty=True)
            (root/'native.json').write_text('{}')
            with self.assertRaises(ValueError):
                validate_work(root)


class Mechanics(unittest.TestCase):
    def test_independent_recurrence(self):
        pair = c.recover(c.archive())
        h = (0,)*6
        history = [0]*3
        clips = 0
        for j in range(120):
            x = 1+(17*j)%90
            history.append(x)
            previous = h
            h = c.update(pair,h,x)
            expected,raw = c.direct(history[-4:],previous)
            self.assertEqual(h,expected)
            clips += int(abs(raw)>1023)
        self.assertGreater(clips,0)

    def test_midpoint(self):
        for x,y,w in [(-1,0,0),(-8,-5,-6),(0,1,0),(7,8,7)]:
            self.assertEqual(sensors.midpoint(x,y),w)
        self.assertEqual((sensors.clamp(-128),sensors.clamp(128)),(-127,127))

    def test_winner(self):
        self.assertEqual(c.best([0,5,5,2]),(1,0))
        self.assertEqual(c.best([0,4,5,2]),(2,1))


class Settlement(unittest.TestCase):
    def test_edges_and_eligibility(self):
        self.assertEqual(family.neighbors(0),{31,1,32,992})
        p = family.Resident
        people = {10:p(0,10,0,0,60,-1,0),11:p(2,11,31,5,80,1,0),
                  12:p(3,12,1,0,59,1,0),13:p(4,13,992,0,60,0,0)}
        choices,_,kids,paid = family.settle(people,20)
        self.assertEqual(choices,{10:13,11:0,12:0,13:10})
        self.assertEqual(kids,[(c.TICK,1,20,10,13)])
        self.assertEqual(paid[20][2],30)
        self.assertEqual(paid[10][2],45)

    def test_competing_sites(self):
        people = {i:family.Resident(i-1,i,site,0,70,trait,0)
                  for i,(site,trait) in enumerate(((2,-1),(3,1),(33,1),(34,-1)),1)}
        _,plans,kids,paid = family.settle(people,5)
        self.assertEqual([x['sites'][0] for x in plans],[1,1])
        self.assertEqual(kids,[(c.TICK,4,5,1,2)])
        self.assertEqual([paid[i][2] for i in range(1,6)],[55,55,70,70,30])
