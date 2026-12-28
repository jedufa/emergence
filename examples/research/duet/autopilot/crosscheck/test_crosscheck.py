"""Use synthetic inputs only. Existing producers may make fixtures, never the answers."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import crosscheck as x
from crosscheck.__main__ import main
from coordinator import mission
from hunt import test_hunt as h
from prospect import sim
from reversals.policy import classify, summarize


class Missions(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.survey = self.root/'samples/run'
        self.fake = h.Fixture()
        stack.enter_context(patch('subprocess.Popen', side_effect=AssertionError('unexpected process')))
        stack.enter_context(patch.object(h.H, 'compile_exe', self.fake.compiler))
        stack.enter_context(patch.object(h.H, 'Witness', self.fake.worker))
        stack.enter_context(patch.object(h.P, 'UNTIL', h.WINDOW))
        stack.enter_context(patch.object(x, 'EVENT_WINDOW', h.WINDOW))

    def build(self, objective='memory', cap=0, survives=False, early=False):
        plan = mission.spec(0,1,1,objective,cap,True)
        mission.put(self.root/'mission.json',plan,False)
        seed, = self.fake.survey(self.survey,[(False,survives,True)])
        (self.survey/'summary.json').unlink()
        if early:
            path = self.survey/'data'/f'{seed}.z'
            start = sim.read_data(path)['start']
            start['census'] = dict.fromkeys(start['census'],0)
            start['development'][-1]['active'] = '0'
            start['development_sha256'] = x._hash(start['development'])
            start['source_sha256'] = ''
            path.unlink()
            sim.write_data(path,dict(start=start,pre_challenge=sim.summary(start),branches=[]))
            (self.survey/'origins.csv').unlink()
        with redirect_stdout(StringIO()):
            mission.run(self.root,plan)
        return x.check(self.root)

    def test_no_entrants(self):
        r = self.build(early=True)
        self.assertEqual((r['distinct_founders'],r['challenge_arms'],r['measured_ticks']), (1,0,57600))
        self.assertEqual(r['survey']['extinct_before_challenge'],1)
        self.assertEqual(r['stages']['survey']['executions'],0)

    def test_zero_cap_no_eligibility(self):
        r = self.build()
        self.assertEqual((r['extra_branches'],r['distinct_intact_only_survivors']), (0,0))
        self.assertEqual((r['challenge_arms'],r['challenge_keys']), (2,2))
        with self.assertRaisesRegex(ValueError,'overlap'):
            x.aggregate([r,r])
        with self.assertRaisesRegex(ValueError,'different engine'):
            x.aggregate([r,dict(r,first=1,engine='changed')])

    def test_zero_cap_eligible(self):
        r = self.build(survives=True)
        self.assertEqual((r['extra_branches'],r['distinct_intact_only_survivors']), (0,1))
        self.assertEqual((r['distinct_followup_origins'],r['challenge_arms']), (0,2))

    def test_read_only_cli(self):
        r = self.build('events',29,True)
        def contents():
            return {p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        before = contents()
        with redirect_stdout(StringIO()) as output, patch('sys.argv',['crosscheck',str(self.root)]):
            main()
        result = json.loads(output.getvalue())
        self.assertEqual(result['runs'],[r])
        self.assertEqual(result['aggregate']['distinct_founders'],1)
        self.assertEqual(contents(),before)
        self.assertEqual((r['challenge_arms'],r['challenge_keys'],r['repeated_intact_controls']), (31,27,4))
        self.assertEqual((r['stages']['births']['executions'],r['extra_branches']), (29,29))
        events = r['events']
        self.assertEqual((events['suffix_contexts'],events['suffix_surviving_sham'],
                          events['suffix_pattern_matches']), (4,3,1))
        self.assertEqual((events['allocation_sensitive'],events['id_only_changes']), (1,1))
        path = next((self.root/'births/run/records').glob('*_reserve.z'))
        data = sim.read_data(path)
        data['receipt']['next_id'] += 1
        path.unlink()
        sim.write_data(path,data)
        with self.assertRaisesRegex(ValueError,'event receipt'):
            x.check(self.root)

    def test_stage_payment_drift(self):
        self.build('events',29,True)
        for name in ('01-births.receipt.json','inbox.json'):
            path = self.root/name
            data = x._load(path)
            receipt = data if 'stage' in data else data['decisions'][0]
            receipt['challenge_world_ticks'] += 1
            path.write_bytes(x._canonical(data))
        with self.assertRaisesRegex(ValueError,'measured work drift'):
            x.check(self.root)

    def test_invalid_skip_even_if_all_ledgers_agree(self):
        self.build(survives=True)
        for name in ('02-masks.json','02-masks.receipt.json','inbox.json'):
            path = self.root/name
            data = x._load(path)
            receipt = data if 'stage' in data else data['decisions'][1]
            receipt['reserve'] = 0
            path.write_bytes(x._canonical(data))
        with self.assertRaisesRegex(ValueError,'incorrect branch reservation'):
            x.check(self.root)

    def test_missing_data_or_receipt(self):
        self.build()
        receipt = self.root/'01-fields.receipt.json'
        original = receipt.read_bytes()
        receipt.unlink()
        with self.assertRaisesRegex(ValueError,'missing receipt'):
            x.check(self.root)
        receipt.write_bytes(original)
        raw = next((self.survey/'data').glob('*.z'))
        raw.write_bytes(raw.read_bytes() + b'junk')
        with self.assertRaisesRegex(ValueError,'invalid compressed'):
            x.check(self.root)


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.start = h.start_state(1,False)
        self.counts = x._Counter()
        self.counts.origins[1] = self.start['prefix'],self.start['source_sha256']

    def test_disagreeing_controls_same_survival(self):
        original = h.measurement(self.start,0,15)['branch']
        self.counts.add('survey',original,('intact',))
        changed = deepcopy(original)
        changed['rows'][1]['active'] = '14'
        with self.assertRaisesRegex(ValueError,'repeated branch disagrees'):
            self.counts.add('masks',changed,('intact',))

    def test_pulse_landmarks(self):
        b = h.measurement(self.start,8,15)['branch']
        args = ('pulse',0,512,3)
        self.counts.add('timing',b,args,dict(release=14))
        with self.assertRaisesRegex(ValueError,'pulse statistics'):
            self.counts.add('recovery',b,args,dict(release=15))

    def test_reversal_selection(self):
        grids = {i:dict(zip(x.DURATIONS,ends)) for i,ends in enumerate(
            [[0,0,0,0,0],[1,1,0,0,0],[0,1,0,1,0],[0,0,0,1,1]])}
        self.assertEqual(x._targets(grids),{2:(256,320),3:(384,448)})

    def test_repeat_order_and_failed_controls(self):
        grids = {1:dict(zip(x.DURATIONS,[0,1,1,1,1]))}
        arms,rows = {},[]
        endpoints = [(6,0,0,5),(6,0,7,0),(6,0,0,0),(6,0,7,5),(6,0,0,5),
                     (0,0,0,5),(0,3,7,0),(6,3,7,5)]
        for i,ends in enumerate(endpoints):
            f = 3260000047+79031*i
            intact,full,a,b = ends
            control,order = classify(*ends)
            for t,end in zip((0,14400,256,320),ends):
                arms[1,f,t] = dict(end=end,release=8)
            rows.append(dict(origin=1,field=f,short=256,long=320,intact=intact,sustained=full,
                             short_end=a,long_end=b,short_at_release=8,long_at_release=8,
                             control=control,order=order,ticks=2000,decisions=20000))
        report = dict(**summarize(rows),original_reversals=1,selected_origins=1,discovery_origins=1,
                      per_origin={'1':summarize(rows)})
        with patch.object(x,'_meters',return_value=arms), patch.object(x,'_csv',return_value=rows):
            r = x._repeat(Path('.'),report,self.counts,0,grids)
            self.assertEqual((r['contexts'],r['matched'],r['excluded']), (8,5,3))
            self.assertEqual((r['matched_longer_only'],r['matched_shorter_only'],r['matched_ties']),
                             (2,1,2))
            self.assertEqual(r['origins_with_any_matched_reversal'],1)
            report['by_control']['matched']['n'] += 1
            with self.assertRaisesRegex(ValueError,'repeat strata'):
                x._repeat(Path('.'),report,self.counts,0,grids)
