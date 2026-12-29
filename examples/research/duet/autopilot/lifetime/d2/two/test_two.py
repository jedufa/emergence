"""Portable checks. Use run.py with the external D4 files for the full check."""
import itertools
import json
import unittest

from . import run


class TwoReadings(unittest.TestCase):
    def test_overlap(self):
        pair = ({'active':4, 'sha256':'a', 'prior':'b'}, {'active':0, 'sha256':'c', 'prior':'d'})
        data = {(1,0):pair}
        self.assertEqual(run.communities([data, data]), {(1,0):(4,0)})
        other = {(1,0):(pair[0],dict(pair[1], prior='e'))}
        with self.assertRaises(ValueError):
            run.communities([data,other])

    def test_placement_denominators(self):
        self.assertEqual(run.occupancy([(0,2),(4,0),(3,1),(3,0),(0,0)]), [2,1,1,1])
        d = json.loads((run.HERE/'results.json').read_text())
        self.assertEqual(len(d['sources']),32)
        a = d['expansion']
        self.assertEqual(sum(a['all']),2*a['tested'])
        totals = [sum(a[k][m][i] for m in '01' for k in ('others','survivors')) for i in range(4)]
        self.assertEqual(totals,a['all'])

    def test_map_specificity(self):
        rows = []
        for m,c,arm in itertools.product('01',run.SCHEDULES,('intact','latest','two','silent','opposite')):
            loss = int((arm=='two' and m=='1') or arm=='latest')
            rows.append(dict(seed='1',map=m,schedule=c,mode=arm,trials=64,hazards=0,
                             equal_adjacent=1,alive=2-loss,living=17-loss,alive_up=loss,
                             alive_down=0,living_up=loss,living_down=0,diverged=loss))
        d = run.summarize(rows,{'1':0})
        self.assertEqual(d['interleaved']['living']['signs'],[1,0,0])
        self.assertEqual(d['both_schedules_maps_endpoints'],[])
        for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0],alive=4)]+rows[1:]):
            with self.assertRaises(ValueError):
                run.summarize(bad,{'1':0})

    def test_published_totals(self):
        a = json.loads((run.HERE/'results.json').read_text())['isolated']
        for c, energy, alive in [('grouped',851657-870080,7729-7740),
                                 ('interleaved',924306-915688,10910-10831)]:
            for e, value in [('alive',alive),('living',energy)]:
                t = a[c][e]
                self.assertEqual(sum(t['signs']),161)
                self.assertEqual(sum(t['non_survivors']),158)
                self.assertEqual(t['net'],value)
                self.assertLessEqual(sum(t['copy_wins_losses']),a[c]['diverged'])
            up, down = a[c]['alive']['copy_wins_losses']
            self.assertEqual(up-down,alive)
