"""Synthetic founder ledgers. No controllers, simulations or archived runs required."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import fcntl
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import crosscheck
from coordinator.attention import evaluate
from coordinator.signals import review
from hunt.test_hunt import Fixture, measurement, WINDOW
from prospect import sim, survey
from origins import query, _Catalog
from origins.__main__ import main


class Founders(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        deny = patch('subprocess.Popen',side_effect=AssertionError('unexpected process'))
        deny.start()
        self.addCleanup(deny.stop)
        self.root = Path(work.name)
        self.samples = self.root/'samples/run'

    def save(self,name,record):
        (self.root/name).write_bytes(sim.encode(record))

    def make(self,first=0,event=False,early=False):
        fake = Fixture()
        configs = [(False,True,False)] if event else [
            (False,True,False),(True,False,False),(True,True,False),(False,False,False)]
        seeds = fake.survey(self.samples,configs)
        plan = survey.spec(first,len(seeds))
        if first:
            # Move the synthetic seeds to a nonzero global block.
            for i,seed in enumerate(seeds):
                path = self.samples/'data'/f'{seed}.z'
                doc = sim.read_data(path)
                path.unlink()
                s = seeds[i] = seed+first*plan['multiplier']
                doc['start']['seed'] = s
                for row in doc['start']['development']:
                    row['seed'] = str(s)
                doc['start']['development_sha256'] = crosscheck._hash(doc['start']['development'])
                doc['pre_challenge']['seed'] = s
                for branch in doc['branches']:
                    branch.update(seed=s,field=s)
                    for row in branch['rows']:
                        row.update(seed=str(s),field=str(s))
                sim.write_data(path.with_name(f'{s}.z'),doc)
        if early:
            path = self.samples/'data'/f'{seeds[-1]}.z'
            start = sim.read_data(path)['start']
            start['census'] = dict.fromkeys(start['census'],0)
            start['development'][-1]['active'] = '0'
            start['development_sha256'] = crosscheck._hash(start['development'])
            start['source_sha256'] = ''
            path.unlink()
            sim.write_data(path,dict(start=start,pre_challenge=sim.summary(start),branches=[]))
        rows = [survey.checked(sim.read_data(self.samples/'data'/f'{s}.z'),s) for s in seeds]
        self.save('samples/run/plan.json',plan)
        (self.samples/'origins.csv').write_bytes(survey.tabulate(rows))
        self.save('samples/run/summary.json',survey.counts(rows))
        mission = dict(first=first,starts=len(rows),index=1,engine=plan['source'],controller='fixture',
                       objective='events' if event else 'survey',extra_cap=29 if event else 0,
                       reference=False,model=None)
        self.save('mission.json',mission)
        reports,decisions = {},[]
        if event:
            seed, = seeds
            directory = self.root/'births/run/records'
            directory.mkdir(parents=True)
            trace = measurement(fake.entries[seed][0],0,15,has_births=False)
            sim.write_data(directory/f'{seed}_trace_trace.z',trace)
            arm = sim.brief(trace['branch'])
            cost = dict(executions=1,challenge_world_ticks=arm['ticks'],
                        challenge_agent_decisions=arm['decisions'])
            case = dict(births_logged=0,eligible_births=0,selected={},ends={},results={},
                        suffix_target=None,suffix_ends={})
            reports['births'] = dict(selected=[seed],eligible=[seed],review={str(seed):case},**cost)
            self.save('births/run/report.json',reports['births'])
            for i,note in enumerate([
                    dict(stage='births',action='run',balance=29,depends_on=[],reserve=29,reason='test'),
                    dict(stage='fields',action='skip',balance=28,depends_on=['births'],reserve=0,
                         reason='fewer than sixteen entrants')],1):
                name = f"{i:02d}-{note['stage']}"
                self.save(name+'.json',note)
                if i==1:
                    note.update(**cost,report_digest=crosscheck._hash(reports['births']))
                self.save(name+'.receipt.json',note)
                decisions.append(note)
        self.save('inbox.json',dict(plan_sha256=crosscheck._hash(mission),decisions=decisions,
                  survey=survey.counts(rows),extra_branches=int(event),unspent=28 if event else 0,
                  **review(rows,reports)))
        self.save('attention.json',evaluate(rows))
        return seeds

    def test_seed_and_global_index_agree(self):
        seeds = self.make(first=200)
        result = query(self.root,index=200)
        self.assertEqual(result,query(self.root,seed=seeds[0]))
        self.assertEqual(result['founder']['structural'],'miss')
        self.assertEqual(result['founder']['behavioral'],'miss')
        self.assertEqual(result['survey']['response_d'],0)
        self.assertTrue((self.root/result['observation']).is_file())
        self.assertEqual(result['original_arms'][0]['end'],15)
        self.assertEqual(result['studies']['recovery']['status'],'not requested')
        with self.assertRaisesRegex(ValueError,'outside'):
            query(self.root,index=0)

    def test_misses_are_distinct_from_false_alarms_and_queue_misses(self):
        seeds = self.make()
        self.assertEqual(query(self.root,group='misses')['matched'],2)
        self.assertEqual(query(self.root,group='false-alarms')['rows'][0]['seed'],seeds[1])
        queue = query(self.root,group='queue-misses')
        self.assertTrue(queue['rows'])
        self.assertTrue(all(r['intact'] and not r['combined_rank'] for r in queue['rows']))
        page = query(self.root,group='unfollowed',limit=1,offset=1)
        self.assertEqual((page['matched'],page['rows'][0]['seed']), (2,seeds[2]))

    def test_no_challenge(self):
        self.make(early=True)
        detail = query(self.root,index=3)
        self.assertIsNone(detail['attention'])
        self.assertIsNone(detail['founder']['structural'])
        self.assertEqual(detail['original_arms'],[])
        self.assertEqual(query(self.root,group='early-loss')['matched'],1)

    def test_no_birth_trace_still_counts(self):
        self.make(event=True)
        with patch.object(crosscheck,'EVENT_WINDOW',WINDOW):
            trace = query(self.root,index=0)
        self.assertEqual(trace['founder']['followup_arms'],1)
        observed = trace['studies']['births']['observations'][0]
        self.assertEqual(observed['operation'],'trace')
        self.assertTrue((self.root/observed['path']).is_file())
        self.assertEqual(trace['studies']['fields']['status'],'skipped')
        self.assertIn('sixteen',trace['studies']['fields']['reason'])

    def test_reject_changed_review_or_attention(self):
        self.make()
        attention = self.root/'attention.json'
        before = attention.read_bytes()
        self.save('attention.json',{})
        with self.assertRaisesRegex(ValueError,'attention'):
            query(self.root)
        attention.write_bytes(before)
        inbox = json.loads((self.root/'inbox.json').read_bytes())
        self.save('inbox.json',dict(inbox,cases=[]))
        with self.assertRaisesRegex(ValueError,'inbox'):
            query(self.root)

    def test_cli_and_read_only_failures(self):
        self.make()
        def snapshot():
            return {p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        before = snapshot()
        for args in ([],['--index','0'],['--list','misses','--json']):
            with patch('sys.argv',['origins',str(self.root),*args]),redirect_stdout(StringIO()) as out:
                self.assertEqual(main(),0)
            if '--json' in args:
                self.assertEqual(json.loads(out.getvalue())['matched'],2)
        self.assertEqual(snapshot(),before)
        next((self.samples/'data').glob('*.z')).unlink()
        with patch('sys.argv',['origins',str(self.root)]),redirect_stderr(StringIO()) as err:
            self.assertEqual(main(),2)
        self.assertIn('Cannot verify',err.getvalue())

    def test_writer_holds_lock(self):
        self.make()
        fd = os.open(self.root,os.O_RDONLY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                query(self.root)
        finally:
            os.close(fd)

    def test_forecast_directions_and_unmeasured_context(self):
        seed,*others = self.make()
        catalog = _Catalog(self.root)
        self.assertIsNone(catalog._summary(others[0])['recovery_errors'])
        folder = self.root/'release/run'
        (folder/'records').mkdir(parents=True)
        catalog.reports['recovery'] = {'selected_rule':'rich'}
        key = f'{seed}_{seed}'
        self.save('release/run/predictions.json',{key:{'256':{'rich':0},'320':{'rich':1}}})
        start = sim.read_data(self.samples/'data'/f'{seed}.z')['start']
        for duration,end in [(256,15),(320,0)]:
            sim.write_data(folder/'records'/f'{key}_{duration}.z',measurement(start,8,end))
        catalog._forecasts(folder)
        self.assertEqual([x['verdict'] for x in catalog.restoration[seed]],['miss','false alarm'])
        self.assertEqual(catalog.listing('recovery-errors',0,10)['rows'][0]['recovery_errors'],2)
