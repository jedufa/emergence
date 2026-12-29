"""Public totals, independent choice interventions and early removal edge cases."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from . import audit as a
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts import fork


class AuditTests(unittest.TestCase):
    def test_synthetic(self):
        def row(i,slot,energy):
            header=f'{i} 1 4 258 {slot} 0 2'
            if slot<0:
                return header
            return header+f' 878175086299854945 -1 0 0 {energy} 1'+' 0 1 1 0 0 0'*255
        data='\n'.join([row(10,-1,0),row(11,0,1),row(12,0,64)])+'\n'
        with TemporaryDirectory() as tmp:
            raw=subprocess.check_output([a.build(tmp,'replay')],input=data.encode())
        self.assertEqual(len(raw.splitlines()),3*128)
        for line in raw.splitlines():
            i,arm,t,q,*v=map(int,line.split())
            l,r=v[:10],v[10:]
            if i==10:
                self.assertEqual(l,r)
                self.assertEqual(l,[0,0,1,0,0,0,0,0,0,0])
            elif i==11:
                self.assertEqual(l,r)
                self.assertEqual(l,[0,1,0,0,0,1,0,0,0,0])
            else:
                self.assertEqual((l[6],r[6]),(1,1))
                self.assertEqual(l[7]+r[7],1)
                if q in (0,16):
                    self.assertEqual(l[7],int(q==0))

    def test_sign(self):
        # Three non-ties of the same sign plus a tied assignment.
        vals=[1,1,1,0]
        record=dict(wins=3,losses=0,ties=1,total=3,mean=3/128,assigned=3/32768,
                    p=.25,se_across_pools=1/128)
        self.assertFalse(a.verify_contrast(vals,record))
        with self.assertRaises(ValueError):
            a.verify_contrast(vals,dict(record,p=0.))

    def test_public_summary(self):
        totals,saved,checks=a.public(Path(fork.__file__).parent)
        verified=json.loads((a.HERE/'results.json').read_bytes())
        self.assertEqual(verified['birth_difference'],json.loads(json.dumps(checks)))
        self.assertEqual(verified['pair_rows'],32*len(totals))
        self.assertEqual(verified['anchors_sha256'],saved['anchors_sha256'])
        self.assertEqual(verified['replay_sha256'],saved['replay_sha256'])
        self.assertEqual(verified['census_rows'],saved['verified_rows'])
