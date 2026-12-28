"""Offline director and CLI regressions. Run python3 -B -m unittest coordinator.test_mission.

The fake assay runners write small temporary reports. The real coordinator
chooses, accounts for and audits each stage. No archived surveys are required.
"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
import fcntl
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import lab
from coordinator import attention, mission as M, signals
from hunt.policy import interpret
from prospect import survey
from prospect.policy import blind
from prospect.sim import encode, write_data


def row(seed,end=0,restricted=0,flag=0):
    return dict(seed=seed,living=24,carriers=12 if flag else 1,forecast=flag,behavioral=flag,
                response_n=6 if flag else 1,response_d=20,end=end,restricted=restricted,changed=600,
                dev_ticks=57600,dev_decisions=900000,challenge_ticks=18000,challenge_decisions=150000)


def birth_case():
    ends = dict(sham=12,cancel=0,reserve=8,extra=6)
    future = {'200':dict(sham=0,cancel=5,reserve=0,extra=4),
              '201':ends,'202':ends,'203':dict(sham=7,cancel=7,reserve=7,extra=7)}
    return dict(selected={'untransmitted':dict(uid=77,tick=5,copies=0)},
                ends={'untransmitted':ends},suffix_target='untransmitted',suffix_ends=future,
                results={'untransmitted':interpret(ends,list(future.values()))})


class Policy(unittest.TestCase):
    def test_ceiling_and_prerequisite_edges(self):
        rows=[row(i,end=4,flag=1) for i in range(24)]
        expected=dict(fields=64,masks=160,timing=88,recovery=336,repeat=96,births=58,reference=192)
        for stage,ceiling in expected.items():
            with self.subTest(stage=stage):
                self.assertEqual(M.cost(stage,24,24,24),ceiling)
                done={'fields':{},'recovery':{}}
                self.assertEqual(M.admissible(stage,rows,ceiling,done,False),(ceiling,None))
                reserve,reason=M.admissible(stage,rows,ceiling-1,done,False)
                self.assertEqual(reserve,ceiling)
                self.assertTrue(reason)
        self.assertTrue(M.admissible('fields',rows[:15],64,{},False)[1])
        self.assertEqual(M.admissible('fields',rows[:16],64,{},False),(64,None))
        self.assertTrue(M.admissible('reference',rows,192,{},False)[1])
        self.assertTrue(M.admissible('repeat',rows,96,{},False)[1])
        self.assertEqual(M.admissible('repeat',rows,32,{'recovery':{}},False,32),(32,None))
        self.assertTrue(M.admissible('repeat',rows,96,{'recovery':{}},False,0)[1])
        self.assertTrue(M.admissible('recovery',rows,336,{},True)[1])

    def test_selection_denominators(self):
        # A survivor in both controls can be traced for births. It does not
        # qualify for a mechanism or timing experiment on sensitivity.
        rows=[row(1,8,2),row(2,0,2)]
        for stage in ('masks','timing','recovery'):
            self.assertTrue(M.admissible(stage,rows,100,{},False)[1])
        self.assertEqual(M.admissible('births',rows,29,{},False),(29,None))
        rows.append(row(3,8,0))
        self.assertEqual(M.admissible('births',rows,58,{},False),(58,None))
        self.assertEqual(M.admissible('masks',rows,20,{},False),(20,None))

    def test_one_case_per_origin_priority_and_counterexamples(self):
        rows=[row(1,12),row(2,6,9,1),row(3),row(4,8,0,1),row(5,0,0,1),row(6),row(7),row(8),row(9)]
        rows.append(dict(seed=10,living=0))
        data=dict(
            fields=dict(decisions={'2':dict(benefit=True,replicated_error=False,field_sensitive=True)}),
            masks=dict(review={'6':dict(known=7,other=0,fourth=4,probes={'other':{}},questions=['Check.'])}),
            timing=dict(review={'5':dict(timing_changed=True,longer_rescues=[],fourth_failed=False,questions=['Repeat.'])}),
            repeat=dict(per_origin={'7':dict(by_control={'matched':dict(reversal=0,n=2)},all=dict(n=8))}),
            births=dict(review={'4':birth_case()}))
        original=deepcopy((rows,data))
        got=signals.review(rows,data)
        self.assertEqual((rows,data),original)
        self.assertEqual(got['decision_first'],[2,4,1])
        cards={c['origin']:c for c in got['cases']}
        self.assertEqual(len(cards),len(got['cases']))
        self.assertEqual(set(cards),{1,2,4,5,6,7})
        self.assertEqual(len(cards[2]['findings']),2)
        self.assertEqual([x['priority'] for x in cards[5]['findings']],[2,3])
        self.assertEqual(cards[7]['priority'],2)
        evidence=cards[4]['findings'][0]['evidence']
        self.assertEqual(evidence['repeats']['failed_shams'],1)
        self.assertTrue(evidence['repeats']['original']['allocation_sensitive'])
        self.assertEqual(evidence['outcomes'],birth_case()['ends']['untransmitted'])
        self.assertEqual([r['seed'] for r in got['coverage']],
                         [r['seed'] for r in sorted([rows[2],rows[7],rows[8]],key=blind)[:2]])
        self.assertEqual(signals.review(rows[::-1],data),got)

    def test_missing_studies_do_not_become_negative_results(self):
        rows=[row(10),row(11,5,0,1)]
        got=signals.review(rows,{})
        self.assertEqual(got['decision_first'],[])
        self.assertEqual(got['cases'],[])
        self.assertEqual(len(got['coverage']),2)
        self.assertEqual(signals.review([],{}).get('coverage'),[])

    def test_attention_cannot_rank_with_outcomes(self):
        rows=[row(i) for i in range(21)]
        before=attention.evaluate(rows)
        rows[0]['end']=1
        after=attention.evaluate(rows)
        for key in before['budgets']:
            self.assertEqual(before['budgets'][key]['seeds'],after['budgets'][key]['seeds'])
            self.assertEqual(after['budgets'][key]['n'],2)
        with self.assertRaises(ValueError):
            attention.queues(rows)
        with self.assertRaises(ValueError):
            attention.evaluate(rows+[rows[0]])


class FakeStudies:
    """Only native and lower-level assay dispatch are replaced."""
    def __init__(self):
        self.rows=[]
        self.calls=[]
        self.charged=[]
        self.fail=None
        self.overrides={}
        self.repeat_n=32
        self.noisy=False

    def save(self,name,folder,filename,payload,audit):
        path=folder/filename
        self.calls.append((name,audit))
        if self.noisy:
            print('assay progress')
        if self.fail==name:
            raise RuntimeError('interrupted assay')
        if not audit and not path.exists():
            folder.mkdir(parents=True,exist_ok=True)
            self.charged.append(name)
        M.put(path,payload,audit)

    def survey(self,folder,first,n,jobs,audit):
        self.save('survey',folder,'plan.json',survey.spec(first,n),audit)
        directory=folder/'data'
        if not audit:
            directory.mkdir(exist_ok=True)
        for x in self.rows:
            path=directory/f"{x['seed']}.z"
            if not audit and not path.exists():
                write_data(path,x)
            if not path.exists():
                raise FileNotFoundError(path)
        # Keep the survey's interface and receipts while returning synthetic rows.
        M.fixed_file(folder/'origins.csv',survey.tabulate(self.rows),audit)
        M.put(folder/'summary.json',survey.counts(self.rows),audit)
        return deepcopy(self.rows)

    def panel(self,source,target,index,jobs,audit,stop=False):
        a=dict(pairs=32,ticks=96000,decisions=630000,replicated_error=0,field_sensitive=0,
               repeated_loss=1,benefit=0)
        b=dict(pairs=128,ticks=481000,decisions=9000000,replicated_error=1,field_sensitive=2,
               repeated_loss=1,benefit=0)
        if stop:
            self.save('fields',target,'adaptive.json',dict(metrics=a,decisions={}),audit)
            return a
        result=dict(full=b,adaptive=a,fixed=a,high_share=a)
        self.save('reference',target,'comparison.json',result,audit)
        return result

    def runner(self,key,used):
        def execute(*args,**kwargs):
            target=args[2 if key=='repeat' else 1]
            audit=kwargs['audit'] if 'audit' in kwargs else args[-1]
            metrics=dict(executions=used,challenge_world_ticks=used*100,
                         challenge_agent_decisions=used*1400,review={})
            if key=='recovery':
                selected=[r['seed'] for r in self.rows if r['end'] and not r['restricted']]
                def group(include):
                    counts={str(t):[0,len(selected) if include else 0] for t in (256,320,384,448,512)}
                    errors={str(s):[1,5] for s in selected} if include else {}
                    stats=dict(errors=len(errors),n=5*len(errors),seeds=errors,
                               mean_origin_error='1/5' if include else None)
                    return dict(by_duration=counts,evaluation={'duration':stats})
                metrics.update(selected=selected,training=False,selected_rule='duration',
                               original=group(True),additional=group(False))
            if key=='repeat':
                metrics.update(per_origin={},executions=self.repeat_n)
            metrics.update(self.overrides.get(key,{}))
            self.save(key,target,'report.json',metrics,audit)
            return metrics
        return execute

    def prepare(self,source,release,index):
        if not (release/'report.json').exists():
            raise AssertionError('missing recovery parent')
        return dict(schedule=list(range(self.repeat_n))),{}


class Mission(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.tmp=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.out=self.tmp/'mission'
        self.model=self.tmp/'calibration.json'
        self.model.write_bytes(encode(dict(origins=[])))
        self.fake=FakeStudies()
        self.cohort(16)
        stack.enter_context(patch('subprocess.Popen',side_effect=AssertionError('native launches forbidden')))
        stack.enter_context(patch.multiple(M,MODEL=self.model,survey=self.fake.survey,
            panel=self.fake.panel,prepare=self.fake.prepare,
            masks=self.fake.runner('masks',6),timing=self.fake.runner('timing',6),
            recovery=self.fake.runner('recovery',11),repeat=self.fake.runner('repeat',32),
            births=self.fake.runner('births',13)))

    def cohort(self,n):
        plan=survey.spec(0,n)
        self.fake.rows=[row(plan['start']+i*plan['multiplier'],15 if i==0 else 0,flag=int(i==0))
                        for i in range(n)]

    def plan(self,objective='memory',cap=324,reference=True):
        return M.spec(0,len(self.fake.rows),8,objective,cap,reference)

    def files(self):
        return {p.relative_to(self.out):(p.stat().st_mtime_ns,p.read_bytes())
                for p in self.out.rglob('*') if p.is_file()}

    def cli(self,*args):
        buf=StringIO()
        with patch.object(sys,'argv',['lab.py',*map(str,args)]), redirect_stdout(buf), redirect_stderr(StringIO()):
            lab.main()
        return json.loads(buf.getvalue())

    def test_exact_budget_and_reference_delta(self):
        plan=self.plan()
        result=M.run(self.out,plan)
        order=['fields','masks','timing','recovery','repeat','births','reference']
        self.assertEqual(self.fake.charged,['survey',*order])
        self.assertEqual((result['extra_branches'],result['unspent']),(324,0))
        decisions=result['decisions']
        self.assertEqual([x['stage'] for x in decisions],order)
        self.assertEqual([x['reserve'] for x in decisions],[64,20,11,21,32,29,192])
        self.assertEqual([x['executions'] for x in decisions],[64,6,6,11,32,13,192])
        self.assertEqual([x['balance'] for x in decisions],[324,260,254,248,237,205,192])
        self.assertEqual((decisions[-1]['challenge_world_ticks'],decisions[-1]['challenge_agent_decisions']),
                         (481000-96000,9000000-630000))
        self.assertEqual(M.status(self.out)['completed_extra'],324)
        before=self.files()
        self.assertEqual(M.run(self.out,plan),result)
        self.assertEqual(self.fake.charged,['survey',*order])
        count=len(self.fake.calls)
        self.assertEqual(M.run(self.out,plan,audit=True),result)
        self.assertEqual(self.fake.calls[count:],[(k,True) for k in ['survey',*order]])
        self.assertEqual(self.files(),before)

    def test_budget_never_funds_partial_controls(self):
        result=M.run(self.out,self.plan('events',28,True))
        self.assertEqual(self.fake.charged,['survey'])
        self.assertEqual(result['extra_branches'],0)
        self.assertEqual(result['unspent'],28)
        a,b,c=result['decisions']
        self.assertEqual([x['action'] for x in (a,b,c)],['skip']*3)
        self.assertEqual([a['reserve'],b['reserve'],c['reserve']],[29,64,0])
        self.assertIn('requires',c['reason'])
        self.assertFalse((self.out/'births').exists())

    def test_calibration_overlap_blocks_dependent_stages_only(self):
        self.model.write_bytes(encode(dict(origins=[self.fake.rows[0]['seed']])))
        result=M.run(self.out,self.plan('timing',100,False))
        observations={n['stage']:n for n in result['decisions']}
        self.assertEqual(self.fake.charged,['survey','timing','fields'])
        self.assertIn('overlap',observations['recovery']['reason'])
        self.assertIn('requires',observations['repeat']['reason'])
        self.assertEqual(result['unspent'],30)

    def test_repeat_uses_verified_schedule_instead_of_maximum(self):
        self.fake.rows[1]['end']=3
        self.fake.overrides['recovery']=dict(executions=22)
        result=M.run(self.out,self.plan('timing',54,False))
        self.assertEqual(self.fake.charged,['survey','recovery','repeat'])
        self.assertEqual(result['decisions'][1]['reserve'],32)
        self.assertEqual(result['unspent'],0)

    def test_stage_pause_and_prefix_audit(self):
        plan=self.plan('coverage',256,True)
        survey_result=M.run(self.out,plan,until='survey')
        self.assertEqual(survey_result['starts'],16)
        status=M.status(self.out)
        self.assertFalse(status['complete'])
        self.assertEqual((status['saved'],status['completed_extra']),(16,0))
        with self.assertRaises((ValueError,FileNotFoundError)):
            M.run(self.out,plan,audit=True)
        self.assertEqual(self.fake.charged,['survey'])
        note=M.run(self.out,plan,until='fields')
        self.assertEqual(note['executions'],64)
        self.assertFalse(M.status(self.out)['complete'])
        before=self.files()
        self.assertEqual(M.run(self.out,plan,audit=True,until='fields'),note)
        self.assertEqual(before,self.files())
        self.assertEqual(M.run(self.out,plan)['extra_branches'],256)
        self.assertTrue(M.status(self.out)['complete'])

    def test_existing_writer_prevents_second_writer_or_partial_audit(self):
        plan=self.plan('survey',0,False)
        M.run(self.out,plan,until='survey')
        before=self.files()
        fd=os.open(self.out,os.O_RDONLY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for audit in (False,True):
                with self.assertRaises(BlockingIOError):
                    M.run(self.out,plan,audit=audit)
        finally:
            os.close(fd)
        self.assertEqual(self.files(),before)
        self.assertEqual(self.fake.calls,[('survey',False)])

    def test_calibration_changes_invalidate_dependent_mission(self):
        plan=self.plan()
        M.run(self.out,plan,until='survey')
        before=self.files()
        self.model.write_bytes(encode(dict(origins=[self.fake.rows[0]['seed']])))
        with self.assertRaises(ValueError):
            M.run(self.out,plan)
        self.assertEqual(self.files(),before)
        self.assertEqual(self.fake.calls,[('survey',False)])

    def test_interruption_pending_reservation_and_resume(self):
        self.cohort(1)
        plan=self.plan('events',29,False)
        self.fake.fail='births'
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            M.run(self.out,plan)
        status=M.status(self.out)
        self.assertEqual(status['pending'],['births'])
        self.assertFalse(status['complete'])
        self.assertEqual(status['completed_extra'],0)
        self.fake.fail=None
        result=M.run(self.out,plan)
        self.assertEqual((result['extra_branches'],result['unspent']),(13,16))
        self.assertEqual(self.fake.charged,['survey','births'])
        self.assertEqual(M.status(self.out)['pending'],[])
        self.assertEqual(M.run(self.out,plan,audit=True),result)

    def test_incomplete_or_extra_evidence_cannot_report_success(self):
        self.cohort(1)
        plan=self.plan('events',29,False)
        M.run(self.out,plan)
        for missing in (next((self.out/'samples/run/data').glob('*.z')),
                        next(self.out.glob('*births.receipt.json'))):
            with self.subTest(path=missing):
                raw=missing.read_bytes()
                missing.unlink()
                try:
                    self.assertFalse(M.status(self.out)['complete'])
                    with self.assertRaises((ValueError,FileNotFoundError)):
                        M.run(self.out,plan,audit=True)
                    self.assertFalse(missing.exists())
                finally:
                    missing.write_bytes(raw)
        extra=self.out/'99-extra.receipt.json'
        extra.write_bytes(next(self.out.glob('*births.receipt.json')).read_bytes())
        with self.assertRaises(ValueError):
            M.status(self.out)
        with self.assertRaises(ValueError):
            M.run(self.out,plan,audit=True)

    def test_receipt_tampering_is_not_silently_repaired(self):
        plan=self.plan('events',29,False)
        M.run(self.out,plan)
        receipt=next(self.out.glob('*births.receipt.json'))
        receipt.write_bytes(encode(dict(M.read(receipt),executions=0))+b'\n')
        before=self.files()
        for audit in (True,False):
            with self.assertRaises(ValueError):
                M.run(self.out,plan,audit=audit)
        self.assertEqual(self.files(),before)
        self.assertEqual(self.fake.charged,['survey','births'])

    def test_missing_survey_and_tampered_inbox(self):
        plan=self.plan('survey',0,False)
        with self.assertRaises((ValueError, FileNotFoundError)):
            M.run(self.out,plan,audit=True)
        self.assertFalse(self.out.exists())
        M.run(self.out,plan)
        path=self.out/'inbox.json'
        data=M.read(path)
        data['extra_branches']=99
        path.write_bytes(encode(data)+b'\n')
        before=self.files()
        with self.assertRaises(ValueError):
            M.run(self.out,plan,audit=True)
        self.assertEqual(before,self.files())

    def test_model_only_required_for_recovery(self):
        self.model.unlink()
        for stage in ('survey','events','coverage'):
            with self.subTest(objective=stage):
                plan=self.plan(stage,0,False)
                folder=self.tmp/stage
                M.run(folder,plan)
                self.assertTrue(M.status(folder)['complete'])
        for stage in ('memory','timing'):
            with self.assertRaises((FileNotFoundError,ValueError)):
                self.plan(stage,0,False)

    def test_no_entrants_is_complete_with_no_controls_due(self):
        for x in self.fake.rows:
            x.update(living=0,carriers=0,forecast=None,behavioral=None,
                     end=None,restricted=None,changed=None,challenge_ticks=0,challenge_decisions=0)
        plan=self.plan()
        result=M.run(self.out,plan)
        self.assertEqual(self.fake.charged,['survey'])
        self.assertTrue(M.status(self.out)['complete'])
        self.assertEqual(result['survey']['extinct_before_challenge'],16)
        self.assertEqual(result['survey']['entrants'],0)
        self.assertEqual(result['unspent'],plan['extra_cap'])
        self.assertEqual(result['cases'],[])
        self.assertEqual(result['coverage'],[])
        self.assertTrue(all(x['action']=='skip' for x in result['decisions']))
        self.assertEqual(M.run(self.out,plan,audit=True),result)

    def test_reject_incomplete_survey_and_missing_control(self):
        for invalid in ('short','duplicate','end','restricted'):
            with self.subTest(invalid=invalid):
                self.cohort(2)
                plan=self.plan('events',29,False)
                if invalid=='short':
                    self.fake.rows.pop()
                elif invalid=='duplicate':
                    self.fake.rows[1]=deepcopy(self.fake.rows[0])
                else:
                    self.fake.rows[0][invalid]=None
                self.fake.charged.clear()
                dest=self.tmp/invalid
                with self.assertRaises(ValueError):
                    M.run(dest,plan)
                self.assertFalse((dest/'inbox.json').exists())
                self.assertNotIn('births',self.fake.charged)

    def test_reject_invalid_worker_costs_before_receipt(self):
        plan=self.plan('events',29,False)
        for i,bad in enumerate([dict(executions=30),dict(executions=-1),dict(executions=True),
                                dict(executions=1.5),dict(challenge_world_ticks=-1),
                                dict(challenge_agent_decisions=-1)]):
            with self.subTest(bad=bad):
                self.fake.overrides['births']=bad
                folder=self.tmp/f'bad-{i}'
                with self.assertRaises(ValueError):
                    M.run(folder,plan)
                self.assertFalse((folder/'inbox.json').exists())
                self.assertFalse(list(folder.glob('*.receipt.json')))

    def test_invalid_inputs_and_immutable_plan(self):
        for args in [(-1,1,1,'events',1,False),(0,0,1,'memory',1,False),
                     (99999,2,1,'memory',0,False),(0,3,1000,'memory',0,False),
                     (0,1,0,'survey',0,True),(0,1,0,'unknown',0,False),
                     (0,1,0,'memory',-1,False),(0,1,0,'events',True,False)]:
            with self.assertRaises(ValueError):
                M.spec(*args)
        plan=self.plan('events',29,False)
        for jobs in (0,17):
            with self.assertRaises(ValueError):
                M.run(self.out,plan,jobs=jobs)
        with self.assertRaises(ValueError):
            M.run(self.out,plan,until='recovery')
        with self.assertRaises(ValueError):
            M.run(self.out,dict(plan,engine='stale'))
        self.assertFalse(self.fake.calls)
        M.run(self.out,plan,until='survey')
        with self.assertRaises(ValueError):
            M.run(self.out,dict(plan,extra_cap=30))
        self.assertEqual(M.read(self.out/'mission.json'),plan)

    def test_cli_json_only_and_resumable(self):
        self.cohort(1)
        self.fake.rows[0]['restricted']=2
        self.fake.noisy=True
        self.cli('run',self.out,'--objective','survey','--first',0,'--starts',1,
                 '--index',1,'--extra-cap',0,'--until','survey')
        self.assertFalse(self.cli('status',self.out)['complete'])
        result=self.cli('resume',self.out)
        self.assertEqual(result['decision_first'],[self.fake.rows[0]['seed']])
        self.assertTrue(self.cli('status',self.out)['complete'])
        self.assertEqual(self.cli('audit',self.out),result)
        self.assertEqual(self.fake.charged,['survey'])


if __name__=='__main__':
    unittest.main()
