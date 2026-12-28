"""Offline investigation tests. Only the compiler and native session are fakes.

The fixture writes canonical survey and raw documents under a temporary path.
It uses the production survey checks, witness verifier, journal and policy.
Run from autopilot with python3 -B -m unittest hunt.test_hunt
"""
from contextlib import ExitStack
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline.engine import HEADER, encode
from prospect import sim, survey
from reliability import AuditMiss, JournalError
from witness.worker import RECEIPT
from hunt import policy as P
from hunt import study as H


def arms(sham, cancel, reserve, extra):
    return dict(sham=sham, cancel=cancel, reserve=reserve, extra=extra)


class Policy(unittest.TestCase):
    def test_known_identifier_controls(self):
        # Endpoint counts, not data files or historical target IDs.
        short = P.contrast(arms(440, 0, 269, 388))
        self.assertTrue(short['allocation_sensitive'] and short['cancel_change'])
        self.assertFalse(short['reserved_change'] or short['extra_change'])
        full = P.contrast(arms(439, 0, 0, 0))
        self.assertTrue(full['cancel_change'] and full['reserved_change'] and full['extra_change'])
        self.assertFalse(full['allocation_sensitive'])
        earlier = P.contrast(arms(440, 265, 0, 0))
        self.assertTrue(earlier['allocation_sensitive'] and earlier['extra_change'])
        self.assertFalse(earlier['cancel_change'])
        self.assertTrue(earlier['reserved_change'])

    def test_all_binary_patterns_and_rejections(self):
        self.assertEqual(P.ROLES, ('sham', 'cancel', 'reserve', 'extra'))
        self.assertEqual((P.COST, P.LIMIT, P.UNTIL), (29, 2, 3000))
        for s, c, r, e in product((0, 1), repeat=4):
            got = P.contrast(arms(s, 100*c, 512*r, 2*e))
            self.assertEqual([got[k] for k in ('sham_survives', 'cancel_change', 'reserved_change',
                                               'extra_change', 'allocation_sensitive', 'any_change')],
                             [bool(s), s!=c, s!=r, s!=e, c!=r, len({s,c,r,e})>1])
        for bad in (-1, 513, True, 2.0, '0', None):
            with self.assertRaises(ValueError):
                P.contrast(arms(1, bad, 1, 1))
        for bad in ({}, dict(arms(1,1,1,1), unknown=1)):
            with self.assertRaises(ValueError):
                P.contrast(bad)

    def test_priority_and_failed_shams(self):
        allocation = arms(15, 0, 16, 5)
        extra = arms(15, 4, 5, 0)
        both = arms(15, 0, 0, 6)
        no_change = arms(15, 12, 14, 11)
        self.assertIsNone(P.follow({'n':no_change}))
        self.assertEqual(P.follow({'a':both, 'b':extra, 'c':allocation}), 'c')
        self.assertEqual(P.follow({'a':both, 'b':extra}), 'b')
        self.assertEqual(P.follow({'b':both, 'a':both}), 'a')
        got = P.interpret(allocation, [allocation, extra, no_change, arms(0, 2, 0, 0)])
        self.assertEqual((got['suffixes'], got['sham_survived'], got['failed_shams'],
                          got['complete_pattern_repeats']), (4, 3, 1, 1))
        self.assertEqual(got['within_surviving_shams'],
                         dict(cancel_change=1, reserved_change=0, allocation_sensitive=1, extra_change=1))

    def test_nomination_excludes_capacity_and_uses_stable_ties(self):
        frames = [dict(living=n) for n in (256, 512, 38, 17, 7)]
        births = [dict(tick=t, uid=u, copies=n) for t,u,n in
                  [(1,100,900), (2,101,9), (3,102,9), (4,103,0), (4,104,0)]]
        a = P.nominate(7, births, frames)
        b = P.nominate(7, list(reversed(births)), frames)
        self.assertEqual(a,b)
        self.assertEqual(a['transmitted']['uid'],102)
        self.assertEqual(a['untransmitted']['uid'],min((103,104),key=lambda u:P.draw(7,u)))
        self.assertEqual(len({x['uid'] for x in a.values()}),3)
        self.assertEqual(P.nominate(7,births[:1],frames),{})
        self.assertEqual(list(P.nominate(7,births[-1:],frames)),['untransmitted'])
        self.assertEqual(list(P.nominate(7,births[1:2],frames)),['transmitted'])

    def test_selection_prioritizes_one_miss(self):
        rows = [dict(seed=i, living=100, end=12, forecast=True) for i in range(1,6)]
        order = sorted(rows,key=lambda r:P.draw(r['seed']))
        for r in order[-2:]:
            r['forecast'] = False
        seeds = [order[-2]['seed'],order[0]['seed']]
        rows += [dict(seed=60,living=0,end=None,forecast=None),dict(seed=61,living=23,end=0,forecast=False)]
        self.assertEqual(P.select(rows),seeds)
        self.assertEqual(P.select(rows[::-1],1),seeds[:1])
        for limit in (0, 3, 1.0, True):
            with self.assertRaises(ValueError):
                P.select(rows,limit)


# Synthetic observations use ordinary endpoint shapes and a small observation
# horizon. The complete challenge still has all four 3,600-tick windows.
WINDOW = 8
BIRTH_TIMES = (2,4,6)


def row(seed,part,clock,ticks,decisions,living,births=0):
    values = dict.fromkeys(HEADER, '0')
    values.update(seed=str(seed),arm='pool128',part=str(part),duration='2400',
                  start=str(clock),ticks=str(ticks),decisions=str(decisions),checked=str(decisions),
                  active=str(living),resting=str(births),births=str(births))
    return values


def start_state(seed,flag):
    prefix = sim.sha(encode([seed,'prefix']))
    census = dict.fromkeys(sim.CENSUS,0)
    count = 10 if flag else 1
    census.update(living=24, prior=count, only_prior=count, carriers=count)
    tape = []
    for i in range(24):
        r = row(seed,i+1,i*2400,2400,2400*(24 if i else 256),24)
        r.update(phase='source',prefix=prefix)
        tape.append({k:r[k] for k in sim.KEYS})
    return dict(seed=seed,census=census,prefix=prefix,source_sha256=sim.sha(encode([seed,'entry'])),
                development=tape,development_sha256=sim.sha(encode(tape)))


def measurement(start,mode,end,role='trace',target=None,suffix=None,has_births=True):
    """Fixed small fixture with one, zero and mixed transmission paths."""
    seed = start['seed']
    frames, births = [], []
    receipt = dict.fromkeys(RECEIPT,0)
    dropped = role in ('cancel','reserve')
    event_tick = target['tick'] if target else None
    if target:
        debit = 0 if dropped else 15
        receipt.update(hit=1,committed=int(not dropped),after_a=target['energy_a']-debit,
                       after_b=target['energy_b']-debit,
                       next_id=target['uid']+dict(sham=1,cancel=0,reserve=1,extra=2)[role])
    n, rich = 24, 12
    for t in range(WINDOW+1):
        count = int(has_births and t in BIRTH_TIMES and not (dropped and t==event_tick))
        deaths = 5 if t==3 else 0
        n += count-deaths
        if count:
            i = BIRTH_TIMES.index(t)
            ea,eb = [(60,74),(74,75),(75,96)][i]
            rich -= int(ea<75)+int(eb<75)
            if role=='trace':
                copies = (8,0,2)[i]
                births.append(dict(tick=t,uid=1000+i,a=21+i,b=37+i,site=16+i,
                                   energy_a=ea,energy_b=eb,copies=copies,copy0=copies//2,
                                   copy1=copies//2,pedigree=7,copies3600=copies,pedigree3600=8))
        frames.append(dict(tick=t,living=n,energy=1200,births=count,deaths=deaths,rich=rich))
    rows = []
    clock = 57600
    for i in range(4):
        ticks = 3600 if end else (12 if i==0 else 0)
        decisions = n*ticks if i==0 else end*ticks
        if i==0:
            decisions += sum(f['living']-n for f in frames[:-1])
        active = n if end and i==0 else end
        count = sum(f['births'] for f in frames) if i==0 else 0
        r = row(seed,i+1,clock,ticks,decisions,active,count)
        r.update(phase='third' if mode else 'hard',field=str(seed),mode=str(mode),
                 prefix=start['prefix'],source_sha256=start['source_sha256'])
        clock += ticks
        rows.append(r)
    return dict(op=role,target=target,suffix=suffix,until=WINDOW,frames=frames,births=births,
                receipt=receipt,branch=dict(seed=seed,field=seed,mode=mode,rows=rows))


class Fixture:
    """Replay synthetic observations. All persistence and verification remain real."""
    def __init__(self):
        self.entries = {}
        self.opened, self.closed, self.calls = [], [], []
        self.builds = 0
        self.fault = None
        self.fail_once = None
        self.suffixes = []
        self.screen = {2:arms(15,0,0,16), 4:arms(15,0,16,5), 6:arms(15,12,16,0)}
        self.futures = [arms(12,0,16,5), arms(0,6,0,0), arms(15,14,13,12), arms(16,6,5,0)]

    def survey(self,path,configs):
        (path/'data').mkdir(parents=True)
        plan = survey.spec(0,len(configs))
        (path/'plan.json').write_bytes(encode(plan))
        rows = []
        for i,(flag,survived,births) in enumerate(configs):
            seed = plan['start']+i*plan['multiplier']
            start = start_state(seed,flag)
            self.entries[seed] = (start,births)
            branches = [measurement(start,m,15 if survived and not m else 0,
                                    has_births=births)['branch'] for m in (0,8)]
            d = dict(start=start,pre_challenge=sim.summary(start),branches=branches)
            sim.write_data(path/'data'/f'{seed}.z',d)
            rows.append(survey.checked(d,seed))
        (path/'origins.csv').write_bytes(survey.tabulate(rows))
        (path/'summary.json').write_bytes(encode(survey.counts(rows)))
        return list(self.entries)

    def compiler(self,exe):
        self.builds += 1
        exe.touch()
        return H.source_id()

    def worker(self,exe,seed):
        data = self
        class Fake:
            def __enter__(self):
                self.start = deepcopy(data.entries[seed][0])
                data.opened.append(seed)
                return self

            def __exit__(self,*args):
                data.closed.append(seed)

            def measure(self,field,mode,op,target,suffix,until):
                if (field,mode,until)!=(seed,0,WINDOW):
                    raise AssertionError('unexpected worker request')
                t = target['tick'] if target else None
                data.calls.append((seed,t,op,suffix))
                if (t,op)==data.fail_once:
                    data.fail_once = None
                    raise RuntimeError('simulated interruption')
                if suffix is not None:
                    if suffix not in data.suffixes:
                        data.suffixes.append(suffix)
                    end = data.futures[data.suffixes.index(suffix)][op]
                else:
                    end = data.screen[t][op] if target else 15
                r = measurement(self.start,mode,end,op,target,suffix,data.entries[seed][1])
                if data.fault:
                    data.fault(r)
                return r
        return Fake()


class Investigation(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.source=self.root/'survey'
        self.out=self.root/'result'
        self.fake=Fixture()
        stack.enter_context(patch.object(P, 'UNTIL', WINDOW))
        stack.enter_context(patch.object(H, 'compile_exe', self.fake.compiler))
        stack.enter_context(patch.object(H, 'Witness', self.fake.worker))
        # Never compile or spawn a simulation even if the coordinator changes.
        stack.enter_context(patch('subprocess.Popen', side_effect=AssertionError('unexpected process')))

    def invoke(self, audit=False, index=5, limit=2):
        return H.study(self.source,self.out,index,audit=audit,limit=limit)

    def events(self):
        files=sorted((self.out/'journal').glob('[0-9]*.json'))
        return [json.loads(p.read_bytes())['event'] for p in files]

    def snapshot(self):
        return {p.relative_to(self.out):p.read_bytes() for p in self.out.rglob('*') if p.is_file()}

    def test_complete_followup_replay_and_accounting(self):
        seed, = self.fake.survey(self.source, [(False,True,True)])
        result=self.invoke()
        self.assertEqual((result['selected'],result['reserved'],result['executions']), ([seed],29,29))
        self.assertEqual(self.fake.opened,self.fake.closed)
        self.assertEqual((self.fake.opened,self.fake.builds), ([seed],1))
        case=result['review'][str(seed)]
        self.assertEqual(case['eligible_births'],3)
        self.assertEqual({k:v['tick'] for k,v in case['selected'].items()},
                         dict(transmitted=2,untransmitted=4,coverage=6))
        self.assertEqual(case['suffix_target'],'untransmitted')
        focus=case['results']['untransmitted']
        self.assertTrue(focus['original']['allocation_sensitive'])
        self.assertEqual((focus['suffixes'],focus['failed_shams'],focus['complete_pattern_repeats']),(4,1,1))
        for key in ('transmitted','coverage'):
            self.assertEqual(case['results'][key]['suffixes'],0)
        self.assertEqual(len(set(self.fake.suffixes)),4)
        self.assertEqual(case['suffix_ends'],dict(zip(map(str,self.fake.suffixes),self.fake.futures)))
        expected=[(seed,None,'trace',None)]
        expected.extend((seed,t,op,None) for t in BIRTH_TIMES for op in P.ROLES)
        expected.extend((seed,4,op,field) for field in self.fake.suffixes for op in P.ROLES)
        self.assertEqual(self.fake.calls,expected)
        starts=[e for e in self.events() if e['kind']=='start']
        self.assertEqual([x['data']['cost'] for x in starts],[1]+[4]*7)
        self.assertEqual([e['key'] for e in self.events() if e['kind']=='done'],[e['key'] for e in starts])
        docs=[sim.brief(sim.read_data(f)['branch']) for f in (self.out/'records').glob('*.z')]
        self.assertEqual(len(docs),29)
        self.assertEqual(result['challenge_world_ticks'],sum(v['ticks'] for v in docs))
        self.assertEqual(result['challenge_agent_decisions'],sum(v['decisions'] for v in docs))
        before=self.snapshot()
        self.assertEqual(self.invoke(audit=True),result)
        self.assertEqual(self.invoke(),result)
        self.assertEqual(before,self.snapshot())
        self.assertEqual(self.fake.calls,expected)
        self.assertEqual(self.fake.builds,1)

    def test_no_followup_and_no_birth_still_count(self):
        hit,miss,dead = self.fake.survey(self.source,[(True,True,True),(False,True,False),(False,False,True)])
        self.fake.screen={t:arms(15,13,11,8) for t in BIRTH_TIMES}
        report=self.invoke()
        self.assertEqual(report['selected'],[miss,hit])
        self.assertEqual(self.fake.opened,[miss,hit])
        self.assertEqual(self.fake.builds,1)
        self.assertNotIn(dead,report['eligible'])
        self.assertEqual((report['executions'],report['reserved']),(14,58))
        self.assertFalse(self.fake.suffixes)
        self.assertEqual(report['review'][str(miss)]['selected'],{})
        self.assertIsNone(report['review'][str(hit)]['suffix_target'])
        self.assertEqual(self.invoke(audit=True),report)

    def test_empty_survival_pool(self):
        self.fake.survey(self.source,[(False,False,True)])
        report=self.invoke()
        self.assertEqual((report['selected'],report['review'],report['executions'],report['reserved']),([],{},0,0))
        self.assertEqual(self.fake.builds,0)
        self.assertEqual(self.invoke(audit=True),report)

    def test_worker_and_entry_drift_stop_before_measurement(self):
        seed, = self.fake.survey(self.source,[(True,True,True)])
        with patch.object(H,'compile_exe',return_value='stale build'):
            with self.assertRaisesRegex(ValueError,'worker changed'):
                self.invoke()
        self.assertEqual(self.events()[-1]['kind'],'failed')
        self.fake.entries[seed][0]['source_sha256']='different state'
        with self.assertRaisesRegex(ValueError,'source replay drift'):
            self.invoke()
        self.assertFalse(self.fake.calls)
        self.assertEqual(self.fake.opened,self.fake.closed)
        self.assertEqual([e['kind'] for e in self.events()],['start','failed','start','failed'])

    def test_partial_bundle_resume_and_stale_contract(self):
        seed, = self.fake.survey(self.source,[(True,True,True)])
        self.fake.fail_once=(2,'reserve')
        with self.assertRaisesRegex(RuntimeError,'interruption'):
            self.invoke()
        self.assertFalse((self.out/'report.json').exists())
        self.assertEqual(self.fake.opened,self.fake.closed)
        self.assertEqual([e['kind'] for e in self.events()],['start','done','start','failed'])
        before=self.snapshot()
        with self.assertRaises(AuditMiss):
            self.invoke(audit=True)
        with self.assertRaises(JournalError):
            self.invoke(index=6)
        with self.assertRaises(JournalError):
            self.invoke(limit=1)
        self.assertEqual(before,self.snapshot())
        result=self.invoke()
        self.assertEqual(result['executions'],29)
        self.assertEqual(self.fake.calls.count((seed,None,'trace',None)),1)
        self.assertEqual(self.fake.calls.count((seed,2,'reserve',None)),2)
        self.assertEqual(sum(e['kind']=='done' for e in self.events()),8)
        self.assertEqual(self.invoke(audit=True),result)

    def test_reject_unreserved_records_even_with_valid_shape(self):
        seed, = self.fake.survey(self.source,[(False,True,True)])
        folder=self.out/'records'
        folder.mkdir(parents=True)
        sim.write_data(folder/f'{seed}_trace_trace.z',measurement(self.fake.entries[seed][0],0,15))
        with self.assertRaisesRegex(ValueError,'unreserved'):
            self.invoke()
        self.assertFalse(self.fake.calls)

    def test_audit_rejects_altered_raw_missing_raw_and_report(self):
        seed, = self.fake.survey(self.source,[(True,True,True)])
        self.fake.screen={t:arms(15,13,11,8) for t in BIRTH_TIMES}
        self.invoke()
        path=self.out/'records'/f'{seed}_transmitted_extra.z'
        raw=path.read_bytes()
        doc=sim.read_data(path)
        # Keep a valid shape and modify a post-intervention result.
        doc['branch']['rows'][-1]['active']='7'
        sim.write_data(path,doc)
        with self.assertRaisesRegex(ValueError,'altered receipt'):
            self.invoke(audit=True)
        path.unlink()
        with self.assertRaisesRegex(ValueError,'missing intervention record'):
            self.invoke(audit=True)
        path.write_bytes(raw)
        (self.out/'report.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'derived report differs'):
            self.invoke(audit=True)
        self.assertEqual(len(self.fake.calls),13)

    def test_invalid_receipts_and_comparisons_never_commit(self):
        self.fake.survey(self.source,[(True,True,True)])
        def corrupt(r,kind):
            if kind=='trace':
                if r['op']=='trace':
                    r['branch']['rows'][-1]['active']='12'
                return
            if (r['suffix'] is not None)!=(kind=='suffix'):
                return
            t=r['target']['tick'] if r['target'] else None
            if kind=='sham' and r['op']=='sham':
                r['branch']['rows'][-1]['active']='16'
            if kind=='receipt' and r['op']=='extra':
                r['receipt']['next_id']-=1
            if kind=='prefix' and r['op']=='reserve':
                r['frames'][t-1]['energy']+=1
            if kind=='suffix' and r['op']=='sham':
                r['frames'][t]['energy']+=1
            if kind=='balance' and r['op']=='cancel':
                r['frames'][t]['energy']-=1
            if kind=='rich' and r['op']=='reserve':
                r['frames'][t]['rich']-=1
            if kind=='extra' and r['op']=='extra':
                r['frames'][t]['rich']+=1
        for kind in ('trace','sham','receipt','prefix','suffix','balance','rich','extra'):
            with self.subTest(kind=kind):
                self.out=self.root/kind
                self.fake.fault=lambda r:corrupt(r,kind)
                self.fake.suffixes.clear()
                with self.assertRaises(ValueError):
                    self.invoke()
                events=self.events()
                self.assertEqual(events[-1]['kind'],'failed')
                self.assertEqual(sum(e['kind']=='done' for e in events),
                                 0 if kind=='trace' else 4 if kind=='suffix' else 1)
                self.assertNotIn(events[-1]['key'],[e['key'] for e in events if e['kind']=='done'])
                self.assertFalse((self.out/'report.json').exists())

                self.assertTrue(list((self.out/'rejected').glob('*/*.z')))
        self.fake.fault=None
        self.fake.suffixes.clear()
        accepted=self.invoke()
        self.assertEqual(self.invoke(audit=True),accepted)
        self.assertTrue(list((self.out/'rejected').glob('*/*.z')))

    def test_corrupted_journal_and_invalid_index(self):
        self.fake.survey(self.source,[(True,True,False)])
        for index in (-1,1000,True):
            with self.assertRaises(ValueError):
                self.invoke(index=index)
        self.invoke()
        path=self.out/'journal'/'000000000002.json'
        data=json.loads(path.read_bytes())
        data['event']['data']['trace']['end']=0
        path.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
        with self.assertRaises(JournalError):
            self.invoke(audit=True)
        self.assertEqual(len(self.fake.calls),1)


if __name__=='__main__':
    unittest.main()
