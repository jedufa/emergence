import json
import unittest
from . import native as w, audit as a


class Witness(unittest.TestCase):
    def test_no_fictional_rewards(self):
        # Actual cue pair + then -, with a gain then a rest. A gain after
        # the second cue would be a different observation.
        self.assertEqual(a.two_readings([(1,True),(-1,False)]),1)
        self.assertEqual(a.two_readings([(1,True),(-1,True)]),2)

    def test_lengths(self):
        for gap in w.GAPS:
            for flip in range(2):
                tape=list(w.schedule(43,gap,flip))
                self.assertEqual(len(tape),48+3*gap)
                self.assertEqual(sum(row[-1] for row in tape),3)
                for k in range(3):
                    food=[v for j,_,c,v,_ in tape if j==k and c]
                    self.assertEqual(len(food),16)
                    self.assertEqual(food[7]^food[8],flip)
                    if k:
                        self.assertNotEqual(food[0],previous)
                    previous=food[-1]

    def test_archive(self):
        d=json.loads((w.HERE/'results.json').read_text())
        self.assertEqual(d['receipt']['genome'],str(w.DRAW))
        for gap in w.GAPS:
            for flip in range(2):
                r=d['results'][f'{gap}_{flip}']
                self.assertEqual(r['full']['matched'],8)
                self.assertEqual(r['full']['right'],r['full']['resume']*flip)
                self.assertEqual(r['hold']['right'],r['hold']['resume']*(1-flip))
                for key in ('right','resume','net','hit1','hit2'):
                    self.assertEqual(r['full'][key],r['sham'][key])
                    self.assertEqual(r['full'][key],r['once'][key])
                    self.assertEqual(r['toggle'][key],r['full' if gap%2 else 'hold'][key])
