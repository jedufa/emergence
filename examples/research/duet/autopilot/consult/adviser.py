"""Optional, asynchronous consultation. All database writes stay on the supervisor."""
import fcntl
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time

from . import broker
from .contract import CONTRACT, StaleReply, digest, dumps, loads, validate
from .ledger import accept, event, get, memory, put


def queue(db, run, depth, observation, raw_bytes):
    """Call only after all native controls pass. Keep observations even when offline."""
    parent = run['id']
    cfg = get(db, 'config')
    snapshot = digest(observation)
    questions = list(observation['questions'])
    records = observation['evidence']
    quiet = 0 if questions else get(db, 'quiet', 0) + 1
    if quiet == 3 and records:
        questions.append(dict(question='What would distinguish mechanisms missed by these controls?',
                              priority=4, target=None, handle=next(iter(records)),
                              reason='Three consecutive studies without a new lead.'))
        quiet = 0
    put(db, 'quiet', quiet)
    if not questions:
        event(db, 'no_lead', parent)
    for q in questions:
        target = q['target']
        fingerprint = digest([cfg['engine'], q['question'], target, run['source']])
        qid = digest([fingerprint, snapshot])
        if db.execute('SELECT 1 FROM questions WHERE id=?', (qid,)).fetchone():
            event(db, 'duplicate', parent)
            continue
        db.execute('INSERT INTO questions VALUES(?,?,?,?,?)',
                   (qid, fingerprint, parent, q['priority'], dumps(q)))
        prior = memory(db, target)
        reason = None
        if depth >= 2:
            reason = 'generation_limit'
        elif db.execute("""SELECT 1 FROM questions q JOIN requests r ON q.id=r.question
                           WHERE fingerprint=? AND r.state IN ('active','queued')""", (fingerprint,)).fetchone():
            reason = 'already_pending'
        elif any(c['origin'] == run['source'] and c['verdict'] != 'unresolved' for c in prior):
            reason = 'tested_on_same_founders'
        elif db.execute('SELECT count(*) FROM questions WHERE fingerprint=?', (fingerprint,)).fetchone()[0] > 2:
            reason = 'question_limit'
        if reason:
            event(db, 'skipped', parent, reason=reason)
            continue
        rid = 'q' + secrets.token_hex(12)
        handle = q['handle']
        evidence = {k: dict(sha256=digest(v), offset=0) for k, v in records.items()}
        for k in records:
            if k == handle or k.startswith(('ordinary', 'extinct')):
                evidence[k]['record'] = records[k]
        dossier = dict(version=1, request_id=rid, question_id=qid, snapshot_sha256=snapshot,
                       survey=run['source'], parent=parent, depth=depth+1, target=target,
                       target_handle=handle, question=q['question'], reason=q['reason'],
                       alternatives=['field dependence', 'shared response across founders'],
                       caveat='Selected origins. Separate alternate fields from independent founders.',
                       engine=cfg['engine'], policy=cfg['policy'], contract=CONTRACT,
                       summary=observation['summary'], evidence=evidence, raw_bytes=raw_bytes,
                       limits=dict(max_founders=cfg['max_founders'], remaining_ticks=get(db, 'remaining_ticks')),
                       history=prior, extra_reads=0)
        if len(dumps(dossier).encode()) > 16000:
            event(db, 'skipped', parent, reason='dossier_limit')
            continue
        db.execute("INSERT INTO requests(id,question,state,body) VALUES(?,?,'queued',?)",
                   (rid, qid, dumps(dossier)))
        event(db, 'queued', rid, reason=q['reason'], parent=parent)


def fallback(db, rid, code, retry=False):
    row = db.execute('SELECT * FROM requests WHERE id=?', (rid,)).fetchone()
    if not row or row['state'] != 'active':
        return
    again = retry and row['retries'] == 0 and time.time() < row['deadline']
    state = 'queued' if again else 'failed'
    db.execute('UPDATE requests SET state=?,retries=retries+? WHERE id=?', (state, int(again), rid))
    db.execute("""UPDATE attempts SET state='failed',finished=coalesce(finished,?)
                  WHERE request=? AND state IN ('running','received')""", (time.time(), rid))
    event(db, 'retry' if again else 'fallback', rid, reason=code)


def resolve(db, aid):
    """Replayable boundary. The raw bounded terminal reply is already durable."""
    a = db.execute('SELECT * FROM attempts WHERE id=?', (aid,)).fetchone()
    if a['state'] != 'received':
        return
    rid = a['request']
    r = db.execute('SELECT * FROM requests WHERE id=?', (rid,)).fetchone()
    req = json.loads(a['sent'])
    if r['state'] != 'active' or aid != f"{rid}-{r['generation']}":
        with db:
            db.execute("UPDATE attempts SET state='stale' WHERE id=?", (aid,))
            event(db, 'rejected', aid, reason='stale')
        return
    try:
        if a['finished'] > r['deadline']:
            raise StaleReply('late')
        response = validate(a['response'], req)
    except ValueError as exc:
        with db:
            fallback(db, rid, 'invalid_reply', not isinstance(exc, StaleReply))
        return
    action = response['action']
    try:
        with db:
            if action == 'propose':
                accept(db, req, response)
            elif action == 'request_evidence':
                body = json.loads(r['body'])
                obs = json.loads(db.execute('SELECT body FROM evidence WHERE run=?',
                                            (req['parent'],)).fetchone()[0])
                if digest(obs) != req['snapshot_sha256']:
                    raise ValueError('snapshot')
                for k in response['handles']:
                    slot = body['evidence'][k]
                    if 'record' in slot:
                        raise ValueError('already supplied')
                    slot['record'] = obs['evidence'][k]
                    body['extra_reads'] += 1
                if body['extra_reads'] > 3 or len(dumps(body).encode()) > 31000:
                    raise ValueError('evidence budget')
                db.execute("UPDATE requests SET state='queued',body=? WHERE id=?", (dumps(body), rid))
            else:
                db.execute('UPDATE requests SET state=? WHERE id=?', (action, rid))
            db.execute('UPDATE attempts SET state=? WHERE id=?', (action, aid))
            event(db, action, rid)
    except (ValueError, sqlite3.IntegrityError):
        with db:
            event(db, 'rejected', rid, reason='plan_or_evidence_limit')
            fallback(db, rid, 'proposal_rejected')


def host_slot(rid):
    """Serialize consultations across campaigns for this OS account. Count requests, not retries."""
    root = Path(os.environ.get('XDG_STATE_HOME') or Path.home()/'.local/state') / 'duet-consult'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (root / 'slot').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        quota = sqlite3.connect(root / 'limits.sqlite', timeout=0)
        try:
            with quota:
                quota.execute('CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, at REAL)')
                quota.execute('DELETE FROM calls WHERE at<=?', (time.time()-86400,))
                quota.execute('INSERT OR IGNORE INTO calls VALUES(?,?)', (rid, time.time()))
                if quota.execute('SELECT count(*) FROM calls').fetchone()[0] > 4:
                    raise broker.BrokerError('daily_limit')
        finally:
            quota.close()
        return lock
    except BaseException:
        lock.close()
        raise


class Adviser:
    """One bounded worker. An optional provider failure never chooses the next CPU job."""

    def __init__(self, db, profile_path, timeout):
        self.db = db
        self.timeout = timeout
        self.profile = self.worker = self.lock = None
        self.cancel = threading.Event()
        if profile_path is None:
            return
        try:
            if not profile_path.is_file():
                raise ValueError('missing profile')
            with profile_path.open('rb') as f:
                profile = loads(f.read(65537))
            broker.probe(profile)
            if not 0 < timeout <= 1800:
                raise ValueError('timeout')
            self.profile = profile
        except Exception as exc:
            with db:
                event(db, 'fallback', reason=getattr(exc, 'code', 'invalid_profile'))

    def recover(self):
        db = self.db
        for a in list(db.execute("SELECT id FROM attempts WHERE state='received'")):
            resolve(db, a['id'])
        for a in list(db.execute("SELECT * FROM attempts WHERE state='running'")):
            # The exclusive campaign lock has been reacquired. Never automatically
            # redeliver an ambiguous external call until its old lease has expired.
            deadline = db.execute('SELECT deadline FROM requests WHERE id=?', (a['request'],)).fetchone()[0]
            if time.time() >= min(deadline, a['heartbeat'] + 120):
                with db:
                    fallback(db, a['request'], 'lost_worker', True)

    def start(self):
        db = self.db
        if not self.profile or db.execute("SELECT 1 FROM requests WHERE state='active'").fetchone():
            return
        row = db.execute("""SELECT r.* FROM requests r JOIN questions q ON r.question=q.id
            WHERE r.state='queued' ORDER BY r.generation>0 DESC,q.priority,r.rowid LIMIT 1""").fetchone()
        if not row:
            return
        rid = row['id']
        now = time.time()
        deadline = row['deadline'] or now + self.timeout
        if now >= deadline:
            with db:
                db.execute("UPDATE requests SET state='failed' WHERE id=?", (rid,))
                event(db, 'fallback', rid, reason='deadline')
            return
        self.lock = host_slot(rid)
        self.rid = rid
        aid = f"{rid}-{row['generation']+1}"
        request = json.loads(row['body'])
        request.update(attempt_id=aid, deadline=deadline)
        request['history'] = memory(db, request['target'])
        request['limits']['remaining_ticks'] = get(db, 'remaining_ticks')
        if len(dumps(request).encode()) > (32000 if request['extra_reads'] else 16000):
            raise broker.BrokerError('dossier_limit')
        with db:
            db.execute("""UPDATE requests SET state='active',deadline=?,generation=generation+1
                          WHERE id=?""", (deadline, rid))
            db.execute("""INSERT INTO attempts(id,request,provider,started,heartbeat,state,sent)
                        VALUES(?,?,?,?,?,'running',?)""",
                       (aid, rid, self.profile['provider'], now, now, dumps(request)))
            event(db, 'dispatch', aid, provider=self.profile['provider'])
        self.aid, self.rid, self.beat, self.deadline = aid, rid, now, deadline
        self.result = self.error = None
        self.cancel.clear()

        def run():
            try:
                self.result = broker.call(self.profile, request, deadline-time.time(), self.cancel)
            except Exception as exc:
                self.error = exc

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def poll(self):
        db = self.db
        if self.worker.is_alive():
            now = time.time()
            if now >= self.deadline:
                self.cancel.set()
            if now > self.deadline + 12:
                raise broker.BrokerError('worker_timeout')
            if now >= self.beat + 30:
                with db:
                    db.execute('UPDATE attempts SET heartbeat=? WHERE id=?', (now, self.aid))
                self.beat = now
            return
        self.worker = None
        self.lock.close()
        self.lock = None
        if self.result is None:
            code = getattr(self.error, 'code', 'provider_failure')
            retry = getattr(self.error, 'retryable', False)
            with db:
                fallback(db, self.rid, code, retry)
            # A broken provider must not impose the full deadline on every
            # question in a batch. Keep the next question queued for a later opt-in.
            if code in ('quota', 'timeout', 'cancelled', 'unavailable', 'auth_unavailable',
                        'unsafe_transport', 'provider_failure') or time.time() >= self.deadline:
                self.profile = None
            return
        raw, usage = self.result
        with db:
            db.execute("""UPDATE attempts SET response=?,usage=?,finished=?,state='received'
                          WHERE id=? AND state='running'""", (raw, dumps(usage), time.time(), self.aid))
        resolve(db, self.aid)

    def tick(self, launch=True):
        try:
            if self.worker:
                self.poll()
            elif launch and self.profile:
                self.start()
        except Exception as exc:
            self.stop(getattr(exc, 'code', 'adviser_unavailable'))

    def stop(self, code='cancelled'):
        self.profile = None
        self.cancel.set()
        if self.worker and self.worker.ident:
            self.worker.join(11)
        if self.lock:
            self.lock.close()
            self.lock = None
        self.worker = None
        with self.db:
            if hasattr(self, 'rid'):
                fallback(self.db, self.rid, code)
            event(self.db, 'fallback', reason=code)
