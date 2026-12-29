"""Small synthetic checks and independent checks of the published evidence."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ..theory import exact
from ..wild.analyze import saved
from . import analysis
from .run import HERE,ORIGIN,chunks,compile_program


def rows(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


class Synthetic(unittest.TestCase):
    def test_orders(self):
        full = [i for batch in chunks(4) for i in batch]
        self.assertEqual(full[:256],list(range(ORIGIN,ORIGIN+1024,4)))
        self.assertEqual(sorted(full),list(range(ORIGIN,ORIGIN+1024)))

    def test_censoring(self):
        example = dict(tick=65408,end=0,reason=0,births=1)
        self.assertTrue(analysis.verify_life(example))
        self.assertFalse(analysis.verify_life(dict(example,tick=65409)))
        immediate = dict(tick=65536,end=65536,reason=2,births=0)
        self.assertTrue(analysis.verify_life(immediate))
        with self.assertRaises(ValueError):
            analysis.verify_life(dict(immediate,births=1))
        with self.assertRaises(ValueError):
            analysis.score([1,0,1,1,0,75],False)

    def test_starts_and_contrasts(self):
        r = dict(id=1,entrant=257,sign=1,mode=1,slot=1)
        lines = []
        for k in range(8):
            for start in range(4):
                for q in (1,8):
                    event = int(q==1 and start==3)
                    lines.append([1,k,start,q,event,0,1,0,event,90,0,0,1,0,0,80])
        groups = analysis.summarize(r,lines)
        with patch.object(analysis,'REPEATS',32):
            for subset,value in [('balanced',0.25),('observed',1.)]:
                stats = analysis.compare([a for a in groups if a['starts']==subset])
                effect = stats['contrasts']['1_minus_8_births']
                self.assertEqual(effect['estimate'],value)
                self.assertEqual(effect['n'],1)
                self.assertEqual(effect['low'],effect['high'])
        with self.assertRaises(ValueError):
            analysis.summarize(r,lines[:-1])

    def test_source_controls(self):
        with tempfile.TemporaryDirectory() as work:
            exe=compile_program(Path(work),'contest')
            self.assertEqual(subprocess.check_output([exe,'--check']),b'ok\n')


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads((HERE/'results.json').read_text())
        cls.anchors=rows('origins.tsv')
        cls.outcomes=rows('outcomes.tsv')

    def test_live_census(self):
        live={r['id']:r for r in saved()}
        self.assertEqual(self.data['assigned'],1024)
        self.assertEqual(len(self.anchors),1024)
        self.assertEqual(len(self.outcomes),self.data['entrants']*4)
        for r in self.anchors:
            reference=live[int(r['id'])]
            self.assertEqual(bool(int(r['entrant'])),bool(reference['births']))
            self.assertEqual(int(r['all_births']),reference['all_births'])
            self.assertEqual(int(r['terminal']),reference['terminal_size'])

    def test_mutations(self):
        for r in self.anchors:
            if not int(r['entrant']):
                continue
            parent,child = (int(r[k],16) for k in ('parent_word','mutant_word'))
            self.assertEqual(parent^child,1<<int(r['bit']))
            self.assertEqual(exact.classify(child),2)
            self.assertEqual(exact.classify(parent),int(r['parent_class']))
            self.assertLess(int(r['parent_class']),2)

    def test_denominators(self):
        entrants={int(r['id']) for r in self.anchors if int(r['entrant'])}
        for q in (1,8):
            group = [r for r in self.outcomes if int(r['q'])==q and r['starts']=='balanced']
            self.assertEqual({int(r['id']) for r in group},entrants)
            self.assertTrue(all(int(r['pairs'])==32 for r in group))
            for r in group:
                for arm in ('exact','copy'):
                    self.assertEqual(sum(int(r[arm+'_'+k]) for k in ('alive','death','displaced')),32)
                self.assertEqual(sum(int(r[k]) for k in ('wins','losses','ties')),32)
            difference = sum(int(r['exact_births'])-int(r['copy_births']) for r in group)
            value = self.data['primary']['contrasts'][str(q)+'_births']
            self.assertEqual(value['estimate'],round(difference/(32*len(group)),7))
            if q==1:
                self.assertEqual(self.data['availability']['births']['estimate'],
                                 round(difference/(32*len(self.anchors)),7))
