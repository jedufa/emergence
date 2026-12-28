"""Synthetic measurements only. No engine builds, simulation calls or private fixtures."""
import csv
import io
import json
import shutil
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch
from inquiry.diagnose import reasoning

from . import _ordered_probes, check, relays
from .__main__ import main
from .records import COLUMNS, CENSUS, ROOT, encode, read, sha, unpack
from .screen import select

SEED = 2251000001
FIELDS = [3700000001+65537*i for i in range(4)]
GROUPS = ('transmitted','untransmitted','coverage','pedigree')
SCREEN = 'sham cancel reserve extra'.split()
SIX = SCREEN + ['escrow','refund']
ALL = SIX + 'pay_a pay_b refund_a refund_b no_mating no_mating_a no_mating_b rest'.split()


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw = encode(obj)
    path.write_bytes(zlib.compress(raw) if path.suffix=='.z' else raw)
    return sha(raw)


def trajectory(seed, end, mode=None):
    dev = mode is None
    width = 2400 if dev else 3600
    rows = []
    for i in range(24 if dev else 4):
        r = dict.fromkeys(COLUMNS[10:] if dev else COLUMNS, '0')
        r.update(seed=str(seed), part=str(i+1), phase='source' if dev else ('third' if mode else 'hard'),
                 start=str(i*width+(0 if dev else 57600)), arm='pool128', duration='2400',
                 ticks=str(width), active=str(end if i==(23 if dev else 3) else 2),
                 prefix=sha(str(seed).encode()), checked='4800', decisions='4800')
        if not dev:
            r.update(field=str(seed),mode=str(mode),source_sha256=sha(f'state{seed}'.encode()),
                     decisions='7204' if not i else '7200',checked='7204' if not i else '7200',
                     births='4' if not i else '0',resting='4' if not i else '0')
        rows.append(r)
    return rows if dev else dict(seed=seed,field=seed,mode=mode,rows=rows)


def write_survey(root):
    folder = root/'survey'
    save(folder/'plan.json',dict(first=0,n=3,start=SEED,multiplier=15013,arms=[0,8],
         source='test',sampler=sha((ROOT/'prospect/survey.py').read_bytes()),
         adapter=sha((ROOT/'prospect/sim.py').read_bytes())))
    with (folder/'origins.csv').open('w',newline='') as stream:
        for i in range(3):
            seed = SEED+i*15013
            living = 2 if i<2 else 0
            end = 2 if i==0 else 0
            tape = trajectory(seed,living)
            census = dict.fromkeys(CENSUS,0)
            census.update(living=living,carriers=int(i==1),prior=int(i==1))
            start = dict(seed=seed,census=census,prefix=tape[0]['prefix'],development=tape,
                         development_sha256=sha(encode(tape)),
                         source_sha256=sha(f'state{seed}'.encode()) if living else '')
            pre = dict(seed=seed,**census,response_n=0,response_d=0,forecast=i if living else None,
                       behavioral=0 if living else None,dev_ticks=57600,dev_decisions=115200,
                       opening_alive=2,ordinary_alive=2)
            arms = [trajectory(seed,end,0),trajectory(seed,0,8)] if living else []
            raw = dict(start=start,pre_challenge=pre,branches=arms)
            digest = save(folder/'data'/f'{seed}.z',raw)
            row = dict(**pre,source=start['source_sha256'],prefix=tape[0]['prefix'],
                       end=end if living else None,restricted=0 if living else None,
                       changed=0 if living else None, challenge_ticks=28800 if living else 0,
                       challenge_decisions=57608 if living else 0, sha256=digest)
            if not i:
                writer = csv.DictWriter(stream,fieldnames=row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
    save(folder/'summary.json',dict(starts=3,entrants=2,extinct_before_challenge=1,survived=1,
          restricted_survivors=0,flagged=1,false_alarms=1,misses=1,world_ticks=230400,
          agent_decisions=460816))


def receipt(uid, op):
    # Expected physical arm table, independent of the audit's charge formula.
    cell = op.partition('_sense_')[0].partition('_bar_')[0]
    kept, shift, a, b = {
        'cancel':(0,0,0,0), 'reserve':(0,1,0,0), 'escrow':(0,1,15,15),
        'pay_a':(0,1,15,0), 'pay_b':(0,1,0,15), 'extra':(1,2,15,15),
        'refund':(1,1,0,0), 'refund_a':(1,1,0,15), 'refund_b':(1,1,15,0),
    }.get(cell,(1,1,15,15))
    return dict(hit=1,committed=kept,next_id=uid+shift,paid_a=a,paid_b=b,
                after_a=80-a,after_b=75-b,
                sensor_a=65+a if op.endswith('_sense_a') else 80-a,
                sensor_b=60+b if op.endswith('_sense_b') else 75-b,
                external=30*kept-a-b,forced=int(op=='rest'),changed=0)


def fixture(root):
    write_survey(root)
    save(root/'plan.json',dict(first=0,starts=3,index=0,limit=1,historical=False,version=1))
    save(root/'allocation.json',dict(plan=read(root/'plan.json'),fields=FIELDS,reserved=265,
        selected=[SEED],survey=sha((root/'survey/origins.csv').read_bytes())))
    orig = root/'origins'/str(SEED)
    frames = [dict(tick=t,living=3 if 1<=t<=4 else 2,energy=155,rich=2,
                   births=int(1<=t<=4),deaths=int(2<=t<=5)) for t in range(3001)]
    births = [dict(tick=i+1,uid=100+i,a=1,b=2,site=11,energy_a=80,energy_b=75,copies=int(i==0),
                   copy0=int(i==0),copy1=0,pedigree=int(i==0),copies3600=0,pedigree3600=0)
              for i in range(4)]
    save(orig/'trace.z',dict(op='trace',target=None,suffix=None,until=3000,
         receipt=dict.fromkeys(('hit','committed','next_id','after_a','after_b'),0),
         branch=trajectory(SEED,2,0),frames=frames,births=births))
    cases = []
    for i,(group,event) in enumerate(zip(GROUPS,births)):
        losses = [{'cancel','reserve','no_mating','no_mating_at_12','refund_a',
                   'reserve_bar_a_at_11','refund_a_bar_b_at_2','refund_a_bar_b_at_3'},
                  {'extra'},set(),set()][i]
        probes = ['no_mating_at_12','no_mating'] if i==0 else []
        relay = dict(sensors=[],matings=[],repeat=[])
        more = []
        if i==0:
            relay = dict(sensors=[dict(parent='a',paid='sham',free='refund_a'),
                                  dict(parent='b',paid='pay_b',free='reserve')],
                         matings=[dict(parent='a',base='reserve',tick=12,control=11,mate=45,child=120),
                                  dict(parent='b',base='refund_a',tick=2,control=3,mate=61,child=115)],
                         repeat=['reserve_bar_a_at_12'])
            more = ['sham_sense_a','refund_a_sense_a','pay_b_sense_b','reserve_sense_b',
                    'reserve_bar_a_at_12','reserve_bar_a_at_11','refund_a_bar_b_at_2','refund_a_bar_b_at_3']
        def bundle(roles, field):
            results = {}
            for role in roles:
                end = 0 if role in losses or i==0 and field==FIELDS[-1] and role=='sham' else 2
                results[role] = end
                bill = receipt(event['uid'],role)
                family = {}
                for subject in ('a','b','child'):
                    present = subject!='child' or bool(bill['committed'])
                    family[subject] = dict(uid=event['uid' if subject=='child' else subject],
                                           present=present,survived=present and bool(end),
                                           first_mating=None,offspring_count=0)
                if role=='sham' and i==0:
                    family['child'].update(first_mating=dict(tick=12,mate=42,child=112),offspring_count=1)
                if role=='reserve' and i==0:
                    family['a'].update(first_mating=dict(tick=12,mate=45,child=120),offspring_count=1)
                    family['b'].update(first_mating=dict(tick=14,mate=45,child=121),offspring_count=1)
                if role=='refund_a' and i==0:
                    family['b'].update(first_mating=dict(tick=2,mate=61,child=115),offspring_count=1)
                save(orig/group/str(field)/(role+'.z'),
                     dict(op=role,target=event,suffix=field or None,branch=trajectory(SEED,end,0),
                          receipt=bill,family=family,local=[],frames=frames[:event['tick']+97]))
            return results
        ends = bundle(ALL+['no_mating_at_12']+more if i==0 else ALL if i==1 else SCREEN,0)
        repeats = [dict(field=f,ends=bundle(SIX+probes+relay['repeat'],f),match=not (i==0 and f==FIELDS[-1]))
                   for f in FIELDS] if losses else []
        cases.append(dict(seed=SEED,group=group,event=event,ends=ends,hit=bool(losses),
                          classification=reasoning(ends)[0] if losses else 'No endpoint flip',
                          contrasts=reasoning(ends)[2] if losses else [],
                          stable=i==0,probes=probes,repeats=repeats,relays=relay))
    # 1 trace + 23 and 14 original arms + 8 null arms + 36 and 24 suffix arms.
    summary = dict(starts=3,entrants=2,survivors=1,origins=1,logged=4,eligible=4,screened=4,
                   hits=2,followups=106,ticks=230400+106*14400,decisions=460816+106*28804)
    save(root/'report.json',dict(version=1,label='Fresh worlds',historical=False,
                                 cases=cases,summary=summary))
    save(orig/'casebook.json',dict(seed=SEED,logged=4,eligible=4,cases=cases,
         ticks=106*14400,decisions=106*28804,followups=106))


class CheckTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.origin = self.root/'origins'/str(SEED)
        self.report = self.root/'report.json'
        fixture(self.root)
        engine = patch('why_check.records.engine',return_value='test')
        engine.start()
        self.addCleanup(engine.stop)

    def reject(self, path, change, reason):
        original = path.read_bytes()
        obj = unpack(path)[0] if path.suffix=='.z' else read(path)
        change(obj)
        save(path,obj)
        try:
            with self.assertRaisesRegex(ValueError,reason):
                check(self.root)
        finally:
            path.write_bytes(original)

    def test_complete_and_read_only(self):
        def files():
            return {p:p.stat().st_mtime_ns for p in self.root.rglob('*')}
        before = files()
        out = check(self.root)
        self.assertEqual(before,files())
        self.assertEqual(out['checks']['stable'],1)
        self.assertEqual(out['checks']['id_only_changes'],1)
        self.assertEqual(out['checks']['suffix_matches'],7)
        self.assertEqual(out['checks']['suffix_failed_sham'],1)
        self.assertEqual(out['checks']['null_screens'],2)
        self.assertEqual(out['checks']['pedigree_controls'],1)
        self.assertEqual(out['checks']['inert_action_controls'],2)
        self.assertEqual(out['checks']['mating_exclusions'],10)
        self.assertEqual(out['checks']['adjacent_controls'],2)
        self.assertEqual(out['checks']['sensor_swaps'],4)
        self.assertEqual(out['checks']['relay_extensions'],1)
        self.assertEqual(sum(out['executions'].values()),106)
        self.assertEqual(out['survey']['extinct_before_challenge'],1)

    def test_reject_incorrect_interpretation(self):
        self.reject(self.report,lambda d:d['cases'][0].update(classification='Child presence'),'primary interpretation')
        self.reject(self.report,lambda d:d['cases'][1]['contrasts'][0].update(effect=7),'single-factor')
        self.reject(self.report,lambda d:d['cases'][0]['contrasts'].pop(),'single-factor')

    def test_denominators(self):
        self.reject(self.root/'survey/summary.json',lambda d:d.update(entrants=1),'denominators')
        self.reject(self.report,lambda d:d['summary'].update(decisions=0),'costs')
        self.reject(self.report,lambda d:d.update(historical=True),'provenance')
        self.reject(self.root/'survey/data'/f'{SEED}.z',
                    lambda d:d['pre_challenge'].update(forecast=1),'forecast')
        self.reject(self.root/'survey/plan.json',lambda d:d.update(source='other'),'source')
        self.reject(self.root/'allocation.json',lambda d:d.update(reserved=202),'allocation')
        self.reject(self.origin/'casebook.json',lambda d:d.update(followups=93),'ledger')

    def test_coverage_and_ranking(self):
        self.reject(self.report,lambda d:d['cases'].pop(),'missing decision')
        self.reject(self.report,lambda d:d['cases'].append(d['cases'][0]),'duplicate')
        self.reject(self.report,lambda d:d['cases'].reverse(),'ranking')
        self.reject(self.report,lambda d:d['cases'][0].update(probes=['refund_a']),'allocation')
        self.reject(self.report,lambda d:d['cases'][0]['event'].update(uid=999),'selected birth')
        self.reject(self.origin/'trace.z',lambda d:d['births'].pop(),'missing births')
        self.reject(self.report,lambda d:d['cases'][0].update(hit=False),'screen decision')
        self.reject(self.report,lambda d:d['cases'][0].update(stable=1),'screen decision')

    def test_controls(self):
        base = self.origin/'transmitted/0'
        for op,key in [('reserve','next_id'),('escrow','after_a'),('refund','external'),
                       ('pay_a','paid_b'),('refund_b','sensor_b'),('extra','committed')]:
            with self.subTest(op=op):
                self.reject(base/(op+'.z'),lambda d:d['receipt'].update({key:999}),'balance')
        self.reject(base/'rest.z',lambda d:d['branch']['rows'][2].update(prefix='wrong'),'source')
        self.reject(base/'rest.z',lambda d:d['branch']['rows'][2].update(deep='999'),'inert action')
        self.reject(base/'sham.z',lambda d:d['branch']['rows'][2].update(deep='999'),'sham')
        self.reject(base/'cancel.z',lambda d:d['frames'][0].update(energy=900),'pre-event')
        self.reject(base/'no_mating.z',lambda d:d['branch']['rows'][3].update(active='1'),'endpoints')
        self.reject(base/'no_mating_a.z',lambda d:d['family']['a'].update(offspring_count=1),'barred')
        self.reject(base/'reserve.z',lambda d:d['family']['child'].update(present=True),'family')
        self.reject(base/'sham.z',lambda d:d['family']['child'].update(first_mating=None),'endpoints')
        self.reject(base/'refund.z',lambda d:d.update(target={}), 'birth')
        (base/'refund.z').unlink()
        with self.assertRaises(ValueError):
            check(self.root)

    def test_suffixes(self):
        where = self.origin/'transmitted'/str(FIELDS[0])/'escrow.z'
        self.reject(where,lambda d:d.update(suffix=FIELDS[1]),'suffix')
        self.reject(where,lambda d:d['frames'][1].update(energy=512),'suffix')
        self.reject(self.report,lambda d:d['cases'][0]['repeats'][-1].update(match=True),'matches')
        self.reject(self.report,lambda d:d['cases'][0]['repeats'][0]['ends'].update(refund=0),'endpoints')
        (where.parent/'other.z').write_bytes(where.read_bytes())
        with self.assertRaisesRegex(ValueError,'unexpected'):
            check(self.root)

    def test_relay_evidence(self):
        base = self.origin/'transmitted/0'
        self.reject(base/'refund_a_sense_a.z',lambda d:d['receipt'].update(sensor_a=80),'balance')
        self.reject(base/'pay_b_sense_b.z',lambda d:d['receipt'].update(after_b=75),'balance')
        self.reject(base/'reserve.z',lambda d:d['family']['a']['first_mating'].update(mate=58),
                    'mating allocation')
        self.reject(base/'reserve_bar_a_at_12.z',
                    lambda d:d['family']['a'].update(first_mating=dict(tick=12,mate=45,child=120)),
                    'barred parent')
        self.reject(self.report,lambda d:d['cases'][0]['relays']['matings'][0].update(control=13),
                    'mating allocation')
        self.reject(self.report,lambda d:d['cases'][0]['relays'].update(repeat=['reserve']),
                    'mating allocation')
        (self.origin/'transmitted'/str(FIELDS[0])/'reserve.z').unlink()
        with self.assertRaisesRegex(ValueError,'incomplete'):
            check(self.root)

    def test_missed_forecast_first(self):
        rows = {s:{'pre_challenge':{'forecast':int(s!=2)}} for s in range(8)}
        self.assertEqual(select(rows,1),[2])
        self.assertEqual(len(set(select(rows,20))),8)

    def test_empty_screen_includes_trace(self):
        for group in GROUPS:
            shutil.rmtree(self.origin/group)
        path = self.origin/'trace.z'
        trace,_ = unpack(path)
        trace['births'] = []
        for f in trace['frames']:
            f.update(living=2,births=0,deaths=0)
        save(path,trace)
        report = read(self.report)
        report['cases'] = []
        report['summary'].update(logged=0,eligible=0,screened=0,hits=0,followups=1,
                                 ticks=244800,decisions=489620)
        save(self.report,report)
        (self.origin/'casebook.json').unlink()
        with patch('sys.argv',['why_check',str(self.root)]), patch('sys.stdout',new_callable=io.StringIO) as stdout:
            main()
            self.assertEqual(json.loads(stdout.getvalue())['executions'],{'trace':1})

    def test_unregistered_arm_and_trailing_bytes(self):
        folder = self.origin/'coverage/0'
        (folder/'refund.z').write_bytes((folder/'sham.z').read_bytes())
        with self.assertRaisesRegex(ValueError,'unexpected'):
            check(self.root)
        (folder/'refund.z').unlink()
        path = folder/'reserve.z'
        path.write_bytes(path.read_bytes()*2)
        with self.assertRaisesRegex(ValueError,'concatenated'):
            check(self.root)

    def test_probe_priority(self):
        ends = dict.fromkeys(ALL,2)
        ends.update(refund_b=0,pay_a=0)
        self.assertEqual(_ordered_probes(ends,{'tick':1}), ['refund_b','pay_a'])
        ends.update(no_mating_a=0,rest=0,rest_at_21=0)
        self.assertEqual(_ordered_probes(ends,{'tick':1}), ['rest_at_21','rest'])
        ends.update(rest=2)
        with self.assertRaisesRegex(ValueError,'one-tick'):
            _ordered_probes(ends,{'tick':1})


class RelayTest(unittest.TestCase):
    def test_adjoining_control_and_matched_base(self):
        plan = dict(sensors=[dict(parent='b',paid='sham',free='refund_b')],
                    matings=[dict(parent='a',base='pay_a',tick=12,control=11)])
        ends = dict(pay_a=0,pay_a_bar_a_at_12=6,pay_a_bar_a_at_11=0,
                    sham=18,refund_b=0,sham_sense_b=4,refund_b_sense_b=27)
        self.assertEqual(relays.extension(plan,ends,SIX),['pay_a','pay_a_bar_a_at_12'])
        self.assertEqual(relays.extension(plan,ends,SIX+['pay_a']),['pay_a_bar_a_at_12'])
        ends['pay_a_bar_a_at_11'] = 1
        self.assertEqual(relays.extension(plan,ends,SIX),['refund_b','refund_b_sense_b'])
        self.assertEqual(relays.extension(plan,ends,SIX+['refund_b']),['refund_b_sense_b'])
        ends['refund_b_sense_b'] = 0
        self.assertEqual(relays.extension(plan,ends,SIX),[])

    def test_relay_must_share_an_observed_base(self):
        with self.assertRaisesRegex(ValueError,'unmatched relay'):
            relays.verify_arm({'op':'pay_b_sense_a','target':{'tick':1}}, {})
        with self.assertRaisesRegex(ValueError,'outside'):
            relays.decode('cancel_bar_a_at_4')


if __name__ == '__main__':
    unittest.main()
