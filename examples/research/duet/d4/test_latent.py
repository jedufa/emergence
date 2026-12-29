"""Small exhaustive counterexamples and checks of public census joins."""
from hashlib import sha256
from pathlib import Path
from random import Random
from struct import pack
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4 import latent as q


def strand(sensor=False,target=False):
    a = [0]*22
    a[0],a[10],a[17],a[19] = int(sensor),int(target),int(target),-int(target)
    return tuple(a)


def frame(pairs):
    out = bytearray(265472)
    out[31936] = (1<<len(pairs))-1
    for a,b in pairs:
        out.extend(pack('<i22bi22b16xiii',2,*a,2,*b,0,0,0))
    return bytes(out)


A,B,Z = strand(True),strand(False,True),strand()
D = strand(True,True)


class Latent(unittest.TestCase):
    def test_grouping(self):
        # Both parents are noncarriers. The same parent is never paired with itself.
        self.assertEqual(q.group([(D,Z)])[:2],([0]*5,0))
        for pairs,expected in [
                ([(A,Z),(B,Z)],[0,1,0,0,0]),
                ([(A,A),(B,Z)],[0,0,1,0,0]),
                ([(A,A),(B,B)],[0,0,0,0,1]),
                ([(A,A),(B,B),(A,A)],[1,0,0,0,2])]:
            self.assertEqual(q.group(pairs)[0],expected)
            self.assertEqual(q.group(pairs)[:2],q.brute(pairs))
        # Two individuals with identical relevant chromosomes can still differ by draw.
        m = list(Z)
        m[9] = 1
        self.assertEqual(q.group([(D,tuple(m)),(tuple(m),D)]),([0,1,0,0,0],2,2))
        self.assertEqual(q.group([(D,tuple(m))])[0],[0]*5)

    def test_random_pairs(self):
        r = Random(23)
        def draws():
            return tuple(r.choice([-2,-1,0,0,0,1,2]) for _ in range(22))
        for _ in range(20):
            pairs = [(draws(),draws()) for _ in range(12)]
            pairs += [(a,b) for b,a in pairs[:5]]
            self.assertEqual(q.group(pairs)[:2],q.brute(pairs))

    def test_census(self):
        def read(pairs,narrow=0):
            data = frame(pairs)
            return q.census(data,sha256(data).hexdigest(),dict(alive=len(pairs),narrow=narrow))
        latent = read([(A,A),(B,B)])
        none,early,carrier = read([(A,A),(A,A)]),read([]),read([(D,Z)],1)
        for x in (latent,none,early,carrier):
            q.validate(x)
        out = q.summarize([early,none,latent,none,carrier,latent])
        self.assertEqual(out['matched']['empty']['absent'],1)
        self.assertEqual(out['matched']['carrier']['latent'],1)
        self.assertEqual(out['matched']['latent']['absent'],1)
        self.assertEqual(out['arms'][q.paired.ARMS[0]]['complementary'],1)
        self.assertEqual(carrier['tested'],0)
        self.assertEqual(early['tested'],0)
        self.assertEqual(none['tested'],1)
        with self.assertRaisesRegex(ValueError,'roster'):
            read([(D,Z)],0)
        with self.assertRaisesRegex(ValueError,'digest'):
            q.census(frame([]),'',{})
        for change in (dict(successes=5),dict(participants=1),dict(pairs=0),dict(tested=0),dict(four=0)):
            with self.assertRaises(ValueError):
                q.validate({**latent,**change})

    def test_public(self):
        x = q.check(q.r.HERE/'data/latent')
        self.assertEqual(x['founders'],2048)
        self.assertFalse(set(q.COLS)&{'slot','uid','seed','field','alleles','site'})
        for arm in x['arms'].values():
            self.assertEqual(sum(arm[k] for k in q.STATUS),2048)
            self.assertEqual(arm['tested'],arm['entrants']-arm['carrier'])
            self.assertEqual(arm['tested'],arm['latent']+arm['absent'])


if __name__=='__main__':
    unittest.main()
