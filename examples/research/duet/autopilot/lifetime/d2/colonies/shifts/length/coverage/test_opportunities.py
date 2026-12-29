"""Validation of complete exposure, history controls and paired accounting."""
import json
import unittest
from . import opportunities as o


class ExposureTests(unittest.TestCase):
    def test_schedules(self):
        tapes=o.c.tapes(52418833)[3]
        for gap in (6,9):
            new=o.fixed(tapes,gap)
            self.assertEqual(len(new),64)
            for x,y in zip(tapes,new,strict=True):
                self.assertEqual([r for r in x if r[0]],[r for r in y if r[0]])
                self.assertEqual(len(y),198+48*gap)
            # Even an always-gather cell gets all positions in the diagnostic.
            m=(((1,0,0),)*3,)
            results,trace=o.equal(m,new)
            self.assertEqual(results['all'],1536)
            self.assertLess(results['reached'],3072)
            self.assertEqual(results['prefix'],trace.count(2))
            self.assertEqual(results['reached'],3072-trace.count(0))

    def test_history(self):
        for m in o.a.REFS:
            result=o.probes(m)
            self.assertEqual(result['strict'],1)
            for length in o.LENGTHS:
                self.assertEqual(result['paired'+str(length)],56)
        self.assertEqual(o.probes((((0,0,0),)*3,))['strict'],0)

    def test_joint_positions(self):
        self.assertEqual(o.partition([1,0,2,2,2],[2,2,1,2,0]),
                         dict(shared=3,original=2,coverage=2,only_original=1,only_coverage=1))
        with self.assertRaises(ValueError):
            o.partition([1,2],[])

    def test_report(self):
        x=json.loads((o.HERE/'opportunities.json').read_text())
        y=json.loads((o.HERE/'results.json').read_text())
        for name in ('original','coverage'):
            self.assertEqual(x['overlap'][name]+x['overlap']['only_'+name],
                             y[name]['totals']['correct'])
            self.assertEqual(y[name]['totals']['present'],x['present'])
        for k,r in x['outcomes'].items():
            self.assertEqual(r['coverage']-r['original'],r['change']['net'],k)
            self.assertEqual(sum(r['change'][v] for v in ('wins','ties','losses')),256,k)

    def test_only_new_lengths(self):
        from . import unseen
        for seed in unseen.SEEDS:
            for row in zip(*unseen.grid(seed),strict=True):
                signed=[[(q,p,f) for q,p,f in tape if q] for tape in row]
                self.assertEqual(signed[0],signed[1])
                self.assertEqual(signed[0],signed[2])
                for tape,expected in zip(row,unseen.GROUPS.values(),strict=True):
                    self.assertEqual(len(tape),558)
                    gaps=[]
                    n=0
                    for q,_,first in tape:
                        if first:
                            gaps.append(n)
                        n=0 if q else n+1
                    self.assertEqual(sorted(gaps),sorted(12*expected))
        doc=json.loads((o.HERE/'unseen.json').read_text())
        combined=doc['assays']['combined']
        for field in ('original','coverage'):
            self.assertEqual(combined['multiples_minus_others'][field],
                             combined['multiples']['correct'][field]-combined['others']['correct'][field])
            for group in unseen.GROUPS:
                self.assertEqual(combined[group]['correct'][field],sum(
                    doc['assays'][str(s)][group]['correct'][field] for s in unseen.SEEDS))
