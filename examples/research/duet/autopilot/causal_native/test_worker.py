"""Small offline checks plus an opt-in replay of one explicitly supplied recorded birth."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest

from prospect import sim
from . import worker as w


class Offline(unittest.TestCase):
    def setUp(self):
        self.target=dict(tick=40,a=1,b=2,uid=4,site=54,energy_a=65,energy_b=66)

    def test_request_boundaries(self):
        for name in ('no_mating','no_mating_a','no_mating_b','rest'):
            self.assertEqual(w._request(1,name+'_at_41',self.target,2),(name,41))
        for name in ('rest_at_40','no_mating_a_at_39','pay_a_at_41','rest_at_041','rest_at_14401'):
            with self.assertRaises(ValueError):
                w._request(1,name,self.target,None)
        for key,value in [('a',2),('energy_a',59),('site',1024),('tick',0)]:
            with self.assertRaises(ValueError):
                w._request(1,'sham',dict(self.target,**{key:value}),None)

    def test_energy_matrix(self):
        rows={'sham':(1,15,15),'reserve':(0,0,0),'cancel':(0,0,0),'extra':(1,15,15),
              'refund':(1,0,0),'escrow':(0,15,15),'pay_a':(0,15,0),'pay_b':(0,0,15),
              'refund_a':(1,0,15),'refund_b':(1,15,0)}
        for name,(kept,a,b) in rows.items():
            r=dict(hit=1,committed=kept,paid_a=a,paid_b=b,external=30*kept-a-b,
                   next_id=4+{'cancel':0,'extra':2}.get(name,1),after_a=65-a,after_b=66-b,
                   sensor_a=65-a,sensor_b=66-b,forced=0,changed=0)
            self.assertEqual(w._receipt(dict(op=name,receipt=r),self.target,name),bool(kept))
            for key in ('sensor_a','paid_b','next_id','external','committed'):
                with self.assertRaises(ValueError):
                    w._receipt(dict(op=name,receipt=dict(r,**{key:r[key]+1})),self.target,name)

    def test_composed_probes(self):
        baseline=dict(hit=1,committed=0,paid_a=0,paid_b=0,external=0,next_id=5,
                      after_a=65,after_b=66,sensor_a=65,sensor_b=66,forced=0,changed=0)
        name='reserve_sense_a'
        base,at=w._request(1,name,self.target,None)
        self.assertEqual((base,at),('reserve',0))
        modified=dict(baseline,sensor_a=50)
        self.assertFalse(w._receipt(dict(op=name,receipt=modified),self.target,base))
        with self.assertRaises(ValueError):
            w._receipt(dict(op=name,receipt=baseline),self.target,base)
        self.assertEqual(w._request(1,'reserve_bar_b_at_41',self.target,None),('reserve',41))
        for bad in ('pay_a_bar_a','escrow_sense_a_at_41','cancel_sense_a','rest_bar_b_at_44'):
            with self.assertRaises(ValueError):
                w._request(1,bad,self.target,None)

    def test_first_difference_by_tick_then_uid(self):
        def item(rows):
            packed=b''.join(w.ROW.pack(*row) for row in rows)
            return dict(target=self.target,frames=[None]*43,bystanders=w._pack(packed,[3]))
        initial=(9,34,81,0,0)
        base=item([initial,(15,30,81,0,0),(9,64,81,10,17)])
        altered=item([initial,(14,30,81,0,0),(1,0,81,0,0)])
        ref=w._unpack(base)
        d=w._differences(base,altered,ref,41)
        self.assertEqual(d['first_action']['tick'],41)
        self.assertEqual(d['first_action']['sham']['action'],6)
        for k in ('first_reproduction','first_state','first_life'):
            self.assertEqual(d[k]['tick'],42)
            self.assertEqual(d[k]['uid'],3)
        with self.assertRaises(ValueError):
            w._differences(base,altered,ref,42)
        altered['bystanders']['sha256']='bad'
        with self.assertRaises(ValueError):
            list(w.bystander_rows(altered))


def audit_screen(start,screen,old):
    event=old['target']
    seed=start['seed']
    for op,item in screen.items():
        w.verify(item,start,seed,op,event,item['suffix'])
    delta=w.compare(screen,event)
    if screen['sham']['suffix'] is None:
        assert screen['sham']['branch']==old['branch']
        n=min(len(old['frames']),len(screen['sham']['frames']))
        assert screen['sham']['frames'][:n]==old['frames'][:n]
    assert not any(delta['sham'].values())
    for name in ('reserve','cancel'):
        if name in screen:
            assert not screen[name]['family']['child']['present']
    return delta


@unittest.skipUnless(os.environ.get('DUET_CAUSAL_SHAM'),'supply a completed local sham record to opt in')
class Native(unittest.TestCase):
    def test_replay(self):
        path=Path(os.environ['DUET_CAUSAL_SHAM'])
        old=sim.read_data(path)
        self.assertTrue(old['op']=='sham' and old['suffix'] is None)
        event,seed=old['target'],old['branch']['seed']
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'worker'
            self.assertEqual(w.compile_exe(exe),w.source_id())
            with w.Worker(exe,seed) as session:
                requests=list(w.OPS)
                if event['tick']<14400:
                    requests.extend(k+'_at_'+str(event['tick']+1) for k in w.RELAY)
                screen={op:session.measure(seed,op,event) for op in requests}
                audit_screen(session.start,screen,old)
                for op in ('reserve','cancel','extra'):
                    prior=sim.read_data(path.with_name(path.name.removesuffix('sham.z')+op+'.z'))
                    self.assertEqual(prior['target'],event)
                    self.assertEqual(prior['branch'],screen[op]['branch'])
                self.assertEqual(session.measure(seed,'sham',event),screen['sham'])
                corrupted=deepcopy(screen['sham'])
                corrupted['receipt']['sensor_a']+=1
                with self.assertRaises(ValueError):
                    w.verify(corrupted,session.start,seed,'sham',event)
                sibling={op:session.measure(seed,op,event,1) for op in ('sham','refund')}
                audit_screen(session.start,sibling,old)
                for op,r in sibling.items():
                    self.assertEqual(r['frames'][:event['tick']+1],screen[op]['frames'][:event['tick']+1])
                    self.assertEqual(r['receipt'],screen[op]['receipt'])
