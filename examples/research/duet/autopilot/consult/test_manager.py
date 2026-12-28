"""Coordination tests use real SQLite transactions, a worker thread and child processes."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from consult import broker, manager
from consult.adviser import Adviser, queue, resolve
from consult.contract import digest, dumps
from consult.ledger import get, initialize, writer

CFG = dict(first=20, n=1, index=2, campaigns=2, engine='E', policy='P',
           review=None, extra_ticks=7000000, max_founders=4)
TARGET = [1, 0, -1, 1, 0, 0, 0]
OBS = dict(summary={'starts': 1}, evidence={'obs1': {'signature': TARGET}, 'obs2': {'other': 3}},
           questions=[dict(priority=0, question='Field dependence?', handle='obs1',
                           target=TARGET, reason='Opposite outcomes')])


def proposal(req):
    return dict(version=1, action='propose', request_id=req['request_id'],
                attempt_id=req['attempt_id'], snapshot_sha256=req['snapshot_sha256'],
                evidence=['obs1'], hypothesis='Loss', alternative='Retention',
                prediction='Removal loses survival on both eligible fields.',
                falsifier='An informative matched field retains survival after removal.', analysis='matched_removal.v1',
                experiments=[dict(id='new', template='survey.v1', founders=2, range='unused'),
                             dict(id='orig', template='mechanism.v1', source=req['survey'], fields='unused'),
                             dict(id='rep', template='mechanism.v1', source='new', fields='unused')])


def stub(db, root, row, workers, audit=False):
    # The supervisor still owns concurrency, graph progression and error recovery.
    script = """import pathlib,sys
p=pathlib.Path(sys.argv[1])
p.mkdir(exist_ok=True)
for name in ['summary.json','report.json','origins.csv']:
    (p/name).write_text('{}')
"""
    return [sys.executable, '-BS', '-c', script, str(root/'runs'/row['id'])]


class ManagerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, XDG_STATE_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.profile = self.root/'policy.json'
        self.profile.write_text(dumps(dict(provider='bridge', allow_external=True, directory=tmp.name)))
        self.opt = SimpleNamespace(profile=self.profile, timeout=3, jobs=1, min_free_mb=0,
                                   node_seconds=5, daily_seconds=90)

    @contextmanager
    def initial(self, **kw):
        with writer(self.root) as (db, lock):
            initialize(db, {**CFG, **kw})
            with db:
                db.execute("UPDATE runs SET state='audited' WHERE plan='base0000'")
                row = db.execute("SELECT * FROM runs WHERE id='base0000-mechanism'").fetchone()
                db.execute('INSERT INTO evidence VALUES(?,?,?)', (row['id'], digest(OBS), dumps(OBS)))
                queue(db, row, 0, OBS, 4000)
            yield db

    def dispatch(self, db, call):
        adviser = Adviser(db, self.profile, 10)
        with patch.object(broker, 'call', call):
            adviser.tick()
            self.assertIsNotNone(adviser.worker)
            adviser.worker.join(2)
            adviser.tick()
        return adviser

    def baseline(self, db, lock):
        with patch.object(manager, 'command', stub), patch.object(manager, 'observe', return_value=OBS):
            self.assertEqual(manager.supervise(db, lock, self.root, CFG, self.opt), 0)
        self.assertEqual(dict(db.execute('SELECT state,count(*) FROM runs GROUP BY state')), {'audited': 4})

    def test_no_profile_no_probe_no_dispatch(self):
        self.opt.profile = None
        with writer(self.root) as (db, lock), patch.object(broker, 'probe') as probe:
            self.baseline(db, lock)
            probe.assert_not_called()
            self.assertEqual(db.execute('SELECT count(*) FROM attempts').fetchone()[0], 0)

    def test_invalid_profile_continues(self):
        self.profile.write_text('broken')
        with writer(self.root) as (db, lock):
            self.baseline(db, lock)
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE kind='fallback'").fetchone()[0], 1)

    def test_stalled_worker_does_not_gate_next_survey(self):
        second = threading.Event()

        def hang(profile, req, timeout, cancel):
            if not second.wait(2):
                raise RuntimeError()
            raise broker.BrokerError('quota')

        def observe(survey, path):
            if survey.name == 'base0001-survey':
                second.set()
            return OBS

        with writer(self.root) as (db, lock), patch.object(broker, 'call', hang), \
                patch.object(manager, 'command', stub), patch.object(manager, 'observe', observe):
            self.assertEqual(manager.supervise(db, lock, self.root, CFG, self.opt), 0)
            self.assertTrue(second.is_set())
            events = list(db.execute("SELECT kind,ref,detail FROM events ORDER BY seq"))
            fallback = next(i for i, e in enumerate(events) if e[0] == 'fallback')
            self.assertIn('quota', events[fallback][2])
            self.assertIn(('audit', 'base0001-mechanism'), [tuple(e)[:2] for e in events[:fallback]])
            self.assertEqual(db.execute('SELECT count(*) FROM plans').fetchone()[0], 2)

    def test_timeout_and_resume_offline(self):
        self.opt.timeout = .05
        with writer(self.root) as (db, lock):
            self.baseline(db, lock)
            self.assertEqual(dict(db.execute("SELECT state,count(*) FROM requests GROUP BY state")),
                             {'failed': 1, 'queued': 1})
        with writer(self.root) as (db, lock):
            self.opt.profile = None
            self.baseline(db, lock)
            self.assertEqual(db.execute("SELECT sum(starts) FROM runs").fetchone()[0], 4)

    def test_malformed_retry_and_stale_reply(self):
        with self.initial() as db:
            self.dispatch(db, lambda *_: (b'{', {}))
            self.dispatch(db, lambda *_: (b'{', {}))
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'failed')
            self.assertEqual(db.execute('SELECT count(*) FROM attempts').fetchone()[0], 2)
            self.assertEqual(get(db, 'first'), 22)
            self.assertEqual(get(db, 'index'), 4)

    def test_crashing_provider(self):
        with self.initial() as db:
            def crash(*args):
                raise RuntimeError('private details')
            self.dispatch(db, crash)
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'failed')
            self.assertNotIn('private details', str(list(db.execute('SELECT detail FROM events'))))

    def test_atomic_rejection(self):
        with self.initial(extra_ticks=1) as db:
            self.dispatch(db, lambda _, q, *args: (dumps(proposal(q)).encode(), {}))
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'failed')
            self.assertEqual(db.execute('SELECT count(*) FROM plans').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT count(*) FROM allocations').fetchone()[0], 6)
            self.assertEqual(get(db, 'index'), 4)
            self.assertEqual(get(db, 'first'), 22)
            self.assertEqual(get(db, 'remaining_ticks'), 1)

    def test_receipt_recovery_and_duplicate(self):
        with self.initial() as db:
            with patch('consult.adviser.resolve'):
                self.dispatch(db, lambda _, q, *args: (dumps(proposal(q)).encode(), {}))
            aid, state = db.execute('SELECT id,state FROM attempts').fetchone()
            self.assertEqual(state, 'received')
        with writer(self.root) as (db, lock):
            Adviser(db, None, 1).recover()
            resolve(db, aid)
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'accepted')
            self.assertEqual(db.execute('SELECT count(*) FROM plans').fetchone()[0], 3)
            self.assertEqual(db.execute('SELECT count(*) FROM allocations').fetchone()[0], 12)
            self.assertEqual(get(db, 'first'), 24)
            self.assertEqual(get(db, 'index'), 6)
            self.assertEqual(len(manager.ready(db)), 3)

    def test_expired_lease_rejects_late_generation(self):
        with self.initial() as db:
            def stale(_, req, *args):
                return dumps(dict(proposal(req), attempt_id='wrong')).encode(), {}
            self.dispatch(db, stale)
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'failed')
            self.assertEqual(db.execute('SELECT count(*) FROM plans').fetchone()[0], 2)

    def test_lost_worker(self):
        with self.initial() as db:
            with db:
                rid = db.execute('SELECT id FROM requests').fetchone()[0]
                db.execute("UPDATE requests SET state='active',generation=1,deadline=?", (time.time()+30,))
                db.execute("INSERT INTO attempts(id,request,heartbeat,state) VALUES(?,?,0,'running')", (rid+'-1', rid))
            Adviser(db, None, 1).recover()
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'queued')
            self.dispatch(db, lambda _, q, *args: (dumps(proposal(q)).encode(), {}))
            self.assertEqual(db.execute('SELECT generation FROM requests').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'accepted')

    def test_controlled_extra_evidence_and_abstention(self):
        with self.initial() as db:
            def respond(_, req, *args):
                msg = {k: req[k] for k in ('version', 'request_id', 'attempt_id', 'snapshot_sha256')}
                data = req['evidence']['obs2']
                if 'record' in data:
                    msg.update(action='abstain', description='no follow-up')
                else:
                    msg.update(action='request_evidence', handles=['obs2'])
                return dumps(dict(msg, reason='control', evidence=['obs1'])).encode(), {}
            self.dispatch(db, respond)
            self.dispatch(db, respond)
            self.assertEqual(db.execute('SELECT state FROM requests').fetchone()[0], 'abstain')
            self.assertEqual(db.execute('SELECT count(*) FROM plans').fetchone()[0], 2)

    def test_failed_audit_blocks_only_descendants(self):
        with self.initial() as db:
            self.dispatch(db, lambda _, q, *args: (dumps(proposal(q)).encode(), {}))
            rid = db.execute('SELECT id FROM requests').fetchone()[0]
            manager.quarantine(db, rid+'-new', 'test')
            states = dict(db.execute('SELECT id,state FROM runs'))
            self.assertEqual(states[rid+'-rep'], 'blocked')
            self.assertEqual(states[rid+'-orig'], 'ready')
            self.assertEqual(states['base0001-survey'], 'ready')

    def test_baseline_extension_uses_unclaimed_indices(self):
        with self.initial() as db:
            self.dispatch(db, lambda _, q, *args: (dumps(proposal(q)).encode(), {}))
            initialize(db, dict(CFG, campaigns=3))
            self.assertEqual(get(db, 'first'), 25)
            self.assertEqual(get(db, 'index'), 7)
            self.assertEqual(get(db, 'remaining_ticks'), CFG['extra_ticks']-2*86400-2*2764800)
            with self.assertRaises(ValueError):
                initialize(db, CFG)

    def test_failed_dossier_cannot_discard_measurement(self):
        with writer(self.root) as (db, lock), patch.object(manager, 'queue', side_effect=RuntimeError):
            self.baseline(db, lock)
            self.assertEqual(db.execute('SELECT count(*) FROM evidence').fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE kind='fallback'").fetchone()[0], 2)

    def test_failed_launch_releases_budget(self):
        self.opt.daily_seconds = 6
        self.opt.profile = None
        original = manager.subprocess.Popen

        def launch(args, **kw):
            if args[-1].endswith('base0000-survey'):
                raise OSError()
            return original(args, **kw)

        with writer(self.root) as (db, lock), patch.object(manager, 'command', stub), \
                patch.object(manager.subprocess, 'Popen', launch), patch.object(manager, 'observe', return_value=OBS):
            self.assertEqual(manager.supervise(db, lock, self.root, CFG, self.opt), 1)
            self.assertEqual(dict(db.execute('SELECT state,count(*) FROM runs GROUP BY state')),
                             dict(audited=2, quarantined=1, blocked=1))

    def test_runtime_disable_keeps_campaign_running(self):
        (self.root/'AGENTS_OFF').touch()
        with writer(self.root) as (db, lock), patch.object(broker, 'call') as call:
            self.baseline(db, lock)
            call.assert_not_called()
