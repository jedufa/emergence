"""Small bounded contracts only. These tests never launch a scientific worker."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from prospect.sim import encode
from prospect.build import sha
from reliability import AuditMiss
from series import design, dispatch, init, invoke, load, plan_at, process, progress


class Series(unittest.TestCase):
    def setUp(self):
        f = tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.base = Path(f.name)/'series'
        self.d = design(0, 4, 3, 2, 10)
        init(self.base, self.d)
        self.invocations = []

    def fixture(self, path, plan, jobs, deadline, audit=False):
        self.invocations.append((path.name,audit))
        if audit:
            return
        path.mkdir(exist_ok=True)
        (path/'campaign.json').write_bytes(encode(plan))
        review = path/'review'
        review.mkdir(exist_ok=True)
        doc = dict(aggregate=dict(measured_ticks=90, challenge_arms=4,
                                  distinct_founders=8, measured_decisions=480))
        records = {}
        for file in ('Investigator.html','book.json','brief.json','audit.json','Review.md'):
            b = encode(doc) if file=='audit.json' else b'example'
            (review/file).write_bytes(b)
            records[file] = dict(bytes=len(b), sha256=sha(b))
        (review/'receipt.json').write_bytes(encode(dict(plans=plan, files=records, book_revision='test')))

    def test_bounds_and_unique_ranges(self):
        self.assertEqual(self.d['reserve_per_pair'], 2*(4*57600+18*14400))
        self.assertEqual(self.d['founders'], 16)
        missions = [m for i in range(2) for m in plan_at(self.d,i)['missions'].values()]
        self.assertEqual([m['first'] for m in missions],[0,4,8,12])
        self.assertEqual([m['index'] for m in missions],[3,4,5,6])
        for args in [(0,4,3,2,10,1),(99992,4,0,2,0),(0,4,997,2,0),(0,4,0,0,1)]:
            with self.assertRaises(ValueError):
                design(*args)

    def test_abort_resume_and_audit(self):
        with patch('series.dispatch', side_effect=RuntimeError('interruption')):
            with self.assertRaises(RuntimeError):
                process(self.base)
        with patch('series.dispatch', side_effect=self.fixture):
            with self.assertRaises(AuditMiss):
                process(self.base, audit=True)
            a = process(self.base,batch=1)
            self.assertFalse(a['complete'])
            self.assertEqual(a['free_ticks'],self.d['reserve_per_pair'])
            self.assertEqual(a['interruptions'],1)
            self.assertFalse(progress(self.base)['verified'])
            b = process(self.base)
            self.assertEqual(b['measured_ticks'],180)
            self.assertEqual(b['free_ticks'],0)
            self.assertEqual(process(self.base),b)
            self.assertEqual(process(self.base,audit=True),b)
            self.assertEqual(self.invocations,[('pair-0001',False),('pair-0002',False),
                                              ('pair-0001',True),('pair-0002',True)])

    def test_damaged_review_blocks_next_pair(self):
        with patch('series.dispatch', side_effect=self.fixture):
            process(self.base,batch=1)
            (self.base/'pair-0001/review/Review.md').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'artifact changed'):
                process(self.base)
            self.assertEqual(len(self.invocations),1)

    def test_stale_and_conflicting_plans(self):
        with self.assertRaises(ValueError):
            init(self.base,self.d)
        (self.base/'series.json').write_bytes(encode(dict(self.d,pairs=3)))
        with self.assertRaises(ValueError):
            load(self.base)
        (self.base/'campaign.json').write_text('{}')
        with patch('series.invoke') as launch, self.assertRaises(ValueError):
            dispatch(self.base,plan_at(self.d,1),2,None)
        launch.assert_not_called()

    def test_interrupt_running_process_group(self):
        with self.assertRaises(TimeoutError):
            invoke([sys.executable,'-c','import time; time.sleep(20)'], time.monotonic()+.2)
        with self.assertRaises(TimeoutError):
            invoke([sys.executable,'-c','raise SystemExit(1)'], time.monotonic()-1)

    def test_partial_plan(self):
        p = self.base/'pair-0001'
        plan = plan_at(self.d,0)
        p.mkdir()
        (p/'campaign.partial').write_bytes(b'unrelated file')
        with self.assertRaises(ValueError):
            dispatch(p,plan,2,None)
        (p/'campaign.partial').write_bytes(encode(plan)[:100])
        with patch('series.invoke') as launch:
            dispatch(p,plan,2,None)
            self.assertEqual(launch.call_args.args[0][3],'resume')
            self.assertEqual((p/'campaign.json').read_bytes(), encode(plan)+b'\n')

    def test_campaign_arguments(self):
        with patch('series.invoke') as run:
            p = self.base/'pair-0002'
            plan = plan_at(self.d,1)
            dispatch(p,plan,2,None)
            argv, deadline = run.call_args.args
            self.assertEqual(argv[3:],['start',str(p),'--first','8','--size','4','--index','5',
                                       '--extra-cap','10','--jobs','2'])
            p.mkdir()
            (p/'campaign.json').write_bytes(encode(plan))
            dispatch(p,plan,2,None,audit=True)
            self.assertEqual(run.call_args.args[0][3:],['audit',str(p)])
