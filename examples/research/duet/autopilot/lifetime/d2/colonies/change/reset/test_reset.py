"""Cross-check behavior, the earlier tally and closed-loop records."""
import csv
import json
import unittest

from . import census as c, utility as u
from .generate import REPLICATION


def direct(g):
    """Use only the transition bits exercised by the required actions."""
    if g<0 or {g%8,g//8%8}!={1,4}:
        return None
    targets = [1 if (g>>(3*s))&7==4 else -1 for s in (0,1)]
    def step(state,cue,gain):
        return (g>>(6+6*state+2*(cue+1)+gain))&1
    if step(0,0,0)!=step(1,0,0):
        return None
    for s,target in enumerate(targets):
        if (step(s,target,1)!=s or step(s,target,0)==s or
                step(s,-target,0)!=s):
            return None
    return targets[0],targets[step(0,0,0)]


class Reset(unittest.TestCase):
    def test_pilot_correction_and_new_draws(self):
        for path, target in [(REPLICATION.parent/'change/pools.csv',{2:12,3:60}),
                             (c.HERE/'pools.csv',{2:13,3:50})]:
            totals = {2:0,3:0}
            with path.open() as handle:
                for r in csv.DictReader(handle):
                    name = int(r['gap'])
                    if name in totals and int(r['mutate']):
                        g = int(r['draw'])
                        self.assertEqual(c.classify(g),direct(g))
                        totals[name] += direct(g) is not None
            self.assertEqual(totals,target)

    def test_edits_and_census(self):
        got = c.census(c.HERE/'pools.csv')
        self.assertEqual(got,json.loads((c.HERE/'results.json').read_text()))
        data = json.loads((c.HERE/'utility.json').read_text())
        self.assertEqual(sorted(int(g) for g in got['edits']),
                         sorted(g for a in data.values() for g in a['codes']))
        for key,a in data.items():
            for g in a['codes']:
                self.assertEqual(c.label(direct(g)),key)
                h = c.retained(g)
                self.assertIsNone(direct(h))
                self.assertEqual(g&63,h&63)
                for s in range(2):
                    for cue in c.SIGNS:
                        for gain in (0,1):
                            self.assertEqual(c.l.update(g,s,cue,gain),c.l.update(h,s,cue,gain))
                    self.assertEqual(c.l.update(h,s,0,0),s)

    def test_first_tape(self):
        offers = list(u.schedule(u.TAPES.start))
        self.assertEqual(len(offers),128)
        self.assertEqual(offers[0][1:],(False,0))
        data = json.loads((c.HERE/'utility.json').read_text())
        for a in data.values():
            for gap,name in c.ARMS.items():
                events = list(u.tape(offers,-1,gap==3))
                sample = a['assay'][name]['example']
                at = sample['index']
                g = a['codes'][0]
                for arm,code in [('reset',g),('hold',c.retained(g))]:
                    log = u.play(code,events)
                    self.assertEqual([list(t) for t in log[at-5:at+2]],sample[arm])

    def test_independent_lifetime_recount(self):
        # Direct preference rule, no genome decoder or private-state calls.
        data = json.loads((c.HERE/'utility.json').read_text())
        tapes = [list(u.schedule(s)) for s in u.TAPES]
        for (start,fixed) in c.VARIANTS:
            for gap,name in c.ARMS.items():
                stats = data[c.label((start,fixed))]['assay'][name]
                for arm in ('hold','reset'):
                    alive = living = net = 0
                    for offers in tapes:
                        for sign in c.SIGNS:
                            energy, pref = 36,start
                            for cue,flip,blank in offers:
                                if blank:
                                    energy -= min(energy,blank)
                                    if not energy:
                                        break
                                    if arm=='reset':
                                        pref = fixed
                                    if gap==3:
                                        sign = -sign
                                if flip:
                                    sign = -sign
                                if pref!=cue:
                                    energy -= 1
                                elif cue==sign:
                                    energy += 6
                                else:
                                    pref = -pref
                                    energy -= 10
                                if energy<=0:
                                    break
                            alive += energy>0
                            living += max(0,energy)
                            net += energy-36
                    r = stats[arm]
                    self.assertEqual((alive,living,net),(512-r['deaths'],r['living'],r['net']))
