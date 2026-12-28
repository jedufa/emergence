"""Durable coordination state. Native journals remain independent."""
import contextlib
import fcntl
import json
import sqlite3
import time

from .contract import compile_plan, digest, dumps

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
 seq INTEGER PRIMARY KEY, at REAL, kind TEXT, ref TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS questions (
 id TEXT PRIMARY KEY, fingerprint TEXT, run TEXT, priority INTEGER, body TEXT);
CREATE TABLE IF NOT EXISTS requests (
 id TEXT PRIMARY KEY, question TEXT UNIQUE, state TEXT, body TEXT, deadline REAL,
 generation INTEGER DEFAULT 0, retries INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS attempts (
 id TEXT PRIMARY KEY, request TEXT, provider TEXT, started REAL, heartbeat REAL,
 finished REAL, state TEXT, sent TEXT, response BLOB, usage TEXT);
CREATE TABLE IF NOT EXISTS plans (
 id TEXT PRIMARY KEY, depth INTEGER, frozen TEXT, sha TEXT);
CREATE TABLE IF NOT EXISTS allocations (
 seed INTEGER PRIMARY KEY, kind TEXT, run TEXT);
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, plan TEXT, source TEXT, spec TEXT, state TEXT, ticks_bound INTEGER,
 receipt TEXT, result TEXT, starts INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS spend (
 id INTEGER PRIMARY KEY, run TEXT, started REAL, seconds REAL, workers INTEGER, finished REAL);
CREATE TABLE IF NOT EXISTS claims (
 run TEXT PRIMARY KEY, at REAL, signature TEXT, verdict TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS evidence (
 run TEXT PRIMARY KEY, sha TEXT, body TEXT);
"""


@contextlib.contextmanager
def writer(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / 'manager.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with contextlib.closing(sqlite3.connect(root / 'manager.sqlite')) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA synchronous=FULL')
            db.executescript(SCHEMA)
            yield db, lock


def event(db, kind, ref='', **detail):
    db.execute('INSERT INTO events VALUES(NULL,?,?,?,?)', (time.time(), kind, ref, dumps(detail)))


def get(db, key, default=None):
    row = db.execute('SELECT value FROM settings WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db, key, value):
    db.execute('INSERT OR REPLACE INTO settings VALUES(?,?)', (key, dumps(value)))


def reserve(db, plan, nodes, depth, *, request=None, response=None):
    """Call inside the same transaction as accepting a reply or creating the baseline."""
    config = get(db, 'config')
    ids = {n['id']: plan + '-' + n['id'] for n in nodes}
    frozen = dict(nodes=nodes, request=request, response=response,
                  engine=config['engine'], policy=config['policy'])
    db.execute('INSERT INTO plans VALUES(?,?,?,?)', (plan, depth, dumps(frozen), digest(frozen)))
    for n in nodes:
        key = ids[n['id']]
        if n['template'] == 'survey.v1':
            source = None
            seeds = [2251000001 + i * 15013 for i in range(n['first'], n['first'] + n['n'])]
            kind = 'founder'
            bound = n['n'] * (57600 + 2 * 14400)
            put(db, 'first', n['first'] + n['n'])
        else:
            source = ids.get(n['source'], n['source'])
            seeds = [2710000027 + 99041 * (2 * n['index'] + i) for i in range(2)]
            kind = 'field'
            bound = 8 * (57600 + 20 * 14400)
            put(db, 'index', n['index'] + 1)
        db.executemany('INSERT INTO allocations VALUES(?,?,?)', [(s, kind, key) for s in seeds])
        db.execute("""INSERT INTO runs(id, plan, source, spec, state, ticks_bound)
                      VALUES(?,?,?,?, 'ready',?)""", (key, plan, source, dumps(n), bound))
    event(db, 'reserved', plan, depth=depth, nodes=len(nodes), sha=digest(frozen))


def initialize(db, config):
    previous = get(db, 'config')
    first, n, index, count = (config[k] for k in ('first', 'n', 'index', 'campaigns'))
    old = 0
    if previous is not None:
        old = previous['campaigns']
        if previous != dict(config, campaigns=old) or count < old:
            raise ValueError('Resume with identical settings or increase the campaign count.')
        if count == old:
            return
        first, index = get(db, 'first'), get(db, 'index')
    added = count - old
    if not (0 <= first and 1 <= n <= 10000 and 1 <= count <= 1000 and first + n * added <= 100000
            and 0 <= index and index + added <= 1000):
        raise ValueError('Invalid baseline founder or field allocation')
    with db:
        put(db, 'config', config)
        # Baseline work is allocated first and is never displaced. Reserve at
        # least a fifth of the planned worst-case tick budget for it.
        base_bound = count * (n * 86400 + 8 * 345600)
        reserved = db.execute("""SELECT coalesce(sum(ticks_bound),0) FROM runs
                                 JOIN plans ON plans.id=runs.plan WHERE depth>0""").fetchone()[0]
        put(db, 'remaining_ticks', min(config['extra_ticks'], 4 * base_bound) - reserved)
        for i in range(added):
            nodes = [dict(id='survey', template='survey.v1', first=first + i*n, n=n),
                     dict(id='mechanism', template='mechanism.v1', source='survey', index=index+i)]
            reserve(db, f'base{old+i:04}', nodes, 0)


def accept(db, req, reply):
    """Validate costs and commit every allocated key or none. Caller owns transaction."""
    cfg = get(db, 'config')
    rid = req['request_id']
    row = db.execute('SELECT * FROM requests WHERE id=?', (rid,)).fetchone()
    if not row or row['state'] != 'active' or req['attempt_id'] != f"{rid}-{row['generation']}":
        raise ValueError('not the current lease')
    if time.time() > row['deadline']:
        raise ValueError('expired')
    source = db.execute('SELECT * FROM runs WHERE id=?', (req['survey'],)).fetchone()
    if not source or source['state'] != 'audited' or source['source'] is not None:
        raise ValueError('missing survey')
    nodes = compile_plan(reply, req, get(db, 'first'), get(db, 'index'), cfg['max_founders'])
    reserve(db, rid, nodes, req['depth'], request=req, response=reply)
    bound = db.execute('SELECT sum(ticks_bound) FROM runs WHERE plan=?', (rid,)).fetchone()[0]
    left = get(db, 'remaining_ticks') - bound
    if left < 0:
        raise ValueError('extra simulation budget exceeded')
    put(db, 'remaining_ticks', left)
    db.execute("UPDATE requests SET state='accepted' WHERE id=?", (rid,))


def memory(db, target):
    rows = db.execute("""SELECT run,verdict,body FROM claims WHERE signature=?
        ORDER BY at DESC""", (dumps(target),))
    records = []
    seen = set()
    for r in rows:
        if r['verdict'] in seen:
            continue
        seen.add(r['verdict'])
        body = json.loads(r['body'])
        records.append(dict(run=r['run'], verdict=r['verdict'], counts=body['counts'],
                            fresh=body['fresh'], origin=body['source']))
    return records
