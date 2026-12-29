"""Small transmission paths, provenance and public evidence checks."""
from io import BytesIO
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4 import realized as q


def strand(sensor=False,target=False,suppressed=False):
    a = [0]*22
    a[0],a[9] = int(sensor),int(suppressed)
    a[10],a[17],a[19] = int(target),int(target),-int(target)
    return tuple(a)


A,B,D,S = strand(True),strand(False,True),strand(True,True),strand(suppressed=True)
record,death = q.HEAD.pack,q.DEAD.pack


def row(seed,active,births,ticks):
    return dict(seed=seed,entry_active=active,births=births,challenge_births=births,
                challenge_ticks=ticks,active=0,decisions=512*ticks)


def replay(tape,pairs,source):
    living = {i:(p,(i,i),False) for i,p in enumerate(pairs,1)}
    return q.analyze(BytesIO(tape),living,source)


class Realized(unittest.TestCase):
    def test_persistence(self):
        def draw(t,uid):
            return q.segregation.bits(7,57600+t,uid)
        third = draw(2,259)
        hit = (third&1)!=(third>>1)
        fourth = draw(3,260)
        other = 1 if fourth&1 else 2
        tape = (record(1,6,2,2,0)+record(257,1,2,draw(1,257),1)+record(258,3,4,draw(1,258),1)
                +record(2,7,2+hit,1,0)+record(259,257,258,third,hit)
                +record(3,8,3+hit,1,0)+record(260,257,other,fourth,1)
                +record(4,0,0,0,8)+b''.join(death(i) for i in (1,2,3,4,257,258,259,260)))
        pairs = [(A,A),(B,B)]*2
        source = row(7,4,4,4)
        x = replay(tape,pairs,source)
        self.assertEqual((x['from_zero'],x['from_one'],x['from_two']),(2,1,hit))
        self.assertEqual((x['reproducers'],x['carrier_decisions']),(2,7+2*hit))
        self.assertEqual((x['first'],x['last'],x['longest'],x['runs']),(1,3,3,1))
        self.assertEqual((x['entry_possible'],x['choices4'],x['choices']),(2,2,8))
        entry = dict(single=0,successes=4)
        q.validate(x,entry,source,0)
        for change in (dict(peak=0),dict(first=0),dict(choices=7),dict(carriers=0),
                       dict(terminal=1),dict(same_owner=1),dict(reproducers=4)):
            with self.assertRaises(ValueError):
                q.validate({**x,**change},entry,source,0)
        for position in (8,20,24,32,36):
            bad = bytearray(tape)
            bad[position] ^= 1
            with self.assertRaises(ValueError):
                replay(bad,pairs,source)

    def test_return_to_same_owner(self):
        # A directional strand is silenced by the other strand in its entry owner.
        # A descendant and its parent can now independently transmit that strand.
        for seed in range(32):
            a = q.segregation.bits(seed,57601,257)
            b = q.segregation.bits(seed,57602,258)
            if (a>>(b&1))&1==b>>1:
                break
        first = (2,1) if b&1 else (1,2)
        pairs = [(S,D) if b>>1 else (D,S),(S,S)]
        self.assertFalse(any(q.segregation.choices(*pairs)))
        tape = (record(1,3,0,1,0)+record(257,*first,a,0)
                +record(2,4,1,1,0)+record(258,257,1,b,1)
                +record(3,0,0,0,4)+b''.join(death(i) for i in (1,2,257,258)))
        source = row(seed,2,2,3)
        x = replay(tape,pairs,source)
        self.assertEqual((x['choices0'],x['choices1'],x['same_owner_from_zero']),(1,1,1))
        self.assertEqual((x['entry_possible'],x['first_possible'],x['first']),(0,2,2))
        q.validate(x,dict(single=1,successes=0),source,0)
        with self.assertRaises(ValueError):
            q.validate(x,dict(single=0,successes=0),source,0)

    def test_public(self):
        folder = q.r.HERE/'data/realized'
        report = q.check(folder)
        self.assertEqual(report['assigned'],report['entrants']+report['early_losses'])
        self.assertEqual(report['tested']['worlds'],report['entrants']-report['already_present'])
        for key,n in report['tested']['totals'].items():
            self.assertEqual(n,report['latent']['totals'][key]+report['absent']['totals'][key])
        self.assertFalse(set(q.audit.rows(folder/'worlds.csv')[0])&
                         {'id','uid','seed','slot','parent','alleles','site'})


if __name__=='__main__':
    unittest.main()
