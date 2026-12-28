"""Supervise local CPU studies independently of optional research advice."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from prospect.build import ROOT, source_id
from .adviser import Adviser, queue
from .contract import digest, dumps
from .ledger import event, get, initialize, memory, put
from .science import evaluate, observe


def fingerprints():
    paths = [p for d in ('prospect', 'mechanism', 'reliability', 'consult')
             for p in (ROOT / d).iterdir() if p.suffix in ('.py', '.hpp', '.cpp', '.md')
             and not p.name.startswith('test_') and not (d == 'consult' and p.suffix == '.md')]
    return dict(engine=source_id(), policy=digest({str(p.relative_to(ROOT)):
                hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))


def location(root, cfg, key):
    if cfg['review'] and key.startswith('base0000-'):
        return Path(cfg['review'][int(key.endswith('-mechanism'))])
    return root / 'runs' / key


def command(db, root, row, workers, audit=False):
    cfg = get(db, 'config')
    plan = db.execute('SELECT * FROM plans WHERE id=?', (row['plan'],)).fetchone()
    frozen = json.loads(plan['frozen'])
    if digest(frozen) != plan['sha']:
        raise ValueError('plan drift')
    spec = json.loads(row['spec'])
    nodes = {n['id']: n for n in frozen['nodes']}
    source_id_in_plan = spec.get('source')
    expected_source = (row['plan']+'-'+source_id_in_plan if source_id_in_plan in nodes
                       else source_id_in_plan)
    if (nodes.get(spec['id']) != spec or row['id'] != row['plan']+'-'+spec['id']
            or row['source'] != expected_source):
        raise ValueError('run does not match frozen plan')
    key, source = row['id'], row['source']
    path = location(root, cfg, key)
    parent = json.loads(db.execute('SELECT spec FROM runs WHERE id=?', (source,)).fetchone()[0]) if source else spec
    args = [sys.executable, '-BS', '-m', 'consult.native', str(path),
            str(parent['first']), str(parent['n']), str(workers)]
    if source:
        args += ['--source', str(location(root, cfg, source)), '--index', str(spec['index'])]
    if audit or (cfg['review'] and key.startswith('base0000-')):
        args.append('--audit')
    return args


def receipt(path):
    files = ('summary.json', 'origins.csv', 'plan.json', 'report.json', 'probes.csv')
    return {f: hashlib.sha256((path/f).read_bytes()).hexdigest() for f in files if (path/f).is_file()}


def finish(db, root, row):
    key, source = row['id'], row['source']
    cfg = get(db, 'config')
    path = location(root, cfg, key)
    hashes = receipt(path)
    plan = db.execute('SELECT * FROM plans WHERE id=?', (row['plan'],)).fetchone()
    frozen = json.loads(plan['frozen'])
    if digest(frozen) != plan['sha']:
        raise ValueError('plan drift')
    claim = None
    if source:
        survey = location(root, cfg, source)
        if dumps(receipt(survey)) != db.execute('SELECT receipt FROM runs WHERE id=?', (source,)).fetchone()[0]:
            raise ValueError('parent changed')
        obs = observe(survey, path)
        result = obs['summary']
        raw_bytes = sum(p.stat().st_size for p in (survey/'origins.csv', path/'report.json',
                                                   path/'probes.csv') if p.exists())
        if plan['depth']:
            req = frozen['request']
            fresh = source != req['survey']
            claim = evaluate(survey, path, req['target'], fresh)
            claim.update(source=source, plan=row['plan'], parent=req['parent'],
                         evidence_hash=digest(obs), prior=memory(db, req['target']),
                         prediction=frozen['response']['prediction'],
                         alternative=frozen['response']['alternative'],
                         falsifier=frozen['response']['falsifier'])
    else:
        result = json.loads((path/'summary.json').read_bytes())
    with db:
        db.execute("UPDATE runs SET state='audited',receipt=?,result=? WHERE id=?",
                   (dumps(hashes), dumps(result), key))
        event(db, 'audit', key, receipt=digest(hashes), counts=result)
        if claim:
            db.execute('INSERT INTO claims VALUES(?,?,?,?,?)', (key, time.time(), dumps(claim['target']),
                                                                claim['verdict'], dumps(claim)))
            event(db, 'finding', key, verdict=claim['verdict'], fresh=claim['fresh'])
        if source:
            # Persist the scientific receipt even if the optional planner breaks.
            db.execute('INSERT INTO evidence VALUES(?,?,?)', (key, digest(obs), dumps(obs)))
            db.execute('SAVEPOINT consultation')
            try:
                queue(db, row, plan['depth'], obs, raw_bytes)
            except Exception:
                db.execute('ROLLBACK TO consultation')
                event(db, 'fallback', key, reason='dossier_failure')
            db.execute('RELEASE consultation')
    print('audited', key, result, flush=True)


def quarantine(db, key, reason):
    with db:
        db.execute("UPDATE runs SET state='quarantined' WHERE id=?", (key,))
        event(db, 'quarantined', key, reason=reason)
        for child, in list(db.execute("SELECT id FROM runs WHERE source=? AND state='ready'", (key,))):
            db.execute("UPDATE runs SET state='blocked' WHERE id=?", (child,))
            event(db, 'blocked', child, source=key)
    print('quarantined', key, reason, file=sys.stderr, flush=True)


def audit(db, root):
    """Check all finished trajectories and reproduce claims, without any agent."""
    cfg = get(db, 'config')
    if not cfg or any(cfg[k] != v for k, v in fingerprints().items()):
        raise ValueError('missing or changed engine or policy')
    for p in db.execute('SELECT * FROM plans'):
        if digest(json.loads(p['frozen'])) != p['sha']:
            raise ValueError('plan drift')
    for r in db.execute('SELECT * FROM runs ORDER BY rowid'):
        if r['state'] != 'audited':
            raise ValueError('incomplete run ' + r['id'])
        subprocess.run(command(db, root, r, 1, True), cwd=ROOT, check=True)
        path = location(root, cfg, r['id'])
        if dumps(receipt(path)) != r['receipt']:
            raise ValueError('receipt drift')
        if not r['source'] and json.loads((path/'summary.json').read_bytes()) != json.loads(r['result']):
            raise ValueError('survey summary drift')
        if r['source']:
            survey = location(root, cfg, r['source'])
            obs = observe(survey, path)
            stored = db.execute('SELECT * FROM evidence WHERE run=?', (r['id'],)).fetchone()
            if (digest(obs) != stored['sha'] or dumps(obs) != stored['body']
                    or dumps(obs['summary']) != r['result']):
                raise ValueError('evidence drift')
            plan = json.loads(db.execute('SELECT frozen FROM plans WHERE id=?', (r['plan'],)).fetchone()[0])
            if plan['request']:
                parent = db.execute('SELECT sha FROM evidence WHERE run=?',
                                    (plan['request']['parent'],)).fetchone()
                if not parent or parent[0] != plan['request']['snapshot_sha256']:
                    raise ValueError('question evidence drift')
                claim = json.loads(db.execute('SELECT body FROM claims WHERE run=?', (r['id'],)).fetchone()[0])
                req = plan['request']
                result = evaluate(survey, path, req['target'], r['source'] != req['survey'])
                if (any(claim[k] != v for k, v in result.items())
                        or claim['prediction'] != plan['response']['prediction']
                        or claim['falsifier'] != plan['response']['falsifier']
                        or claim['evidence_hash'] != stored['sha']):
                    raise ValueError('claim drift')
    print('All studies and claims verified.')


def terminate(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            proc.wait()


def ready(db):
    return list(db.execute("""SELECT r.* FROM runs r JOIN plans p ON p.id=r.plan
        WHERE state='ready' AND (source IS NULL OR source IN
        (SELECT id FROM runs WHERE state='audited')) ORDER BY p.depth,r.rowid"""))


def supervise(db, lock, root, cfg, opt):
    initialize(db, cfg)
    (root/'runs').mkdir(exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    # Study subprocesses inherit the writer lock. After a supervisor crash a
    # replacement cannot race a child still finishing a native journal.
    with db:
        put(db, 'limits', dict(jobs=opt.jobs, daily_seconds=opt.daily_seconds,
                               min_free_mb=opt.min_free_mb, node_seconds=opt.node_seconds))
        db.execute("UPDATE runs SET state='ready' WHERE state='running'")
        # A previous coordinator may have died before settling its time reservation.
        db.execute("UPDATE spend SET finished=min(?,started+seconds) WHERE finished IS NULL", (time.time(),))
    adviser = Adviser(db, None if (root/'AGENTS_OFF').exists() else opt.profile, opt.timeout)
    active = {}
    paused = cancelled = False
    last_recover = 0
    try:
        while True:
            if (root/'CANCEL').exists():
                cancelled = True
                break
            paused = (root/'PAUSE').exists()
            if adviser.profile and (root/'AGENTS_OFF').exists():
                adviser.stop('operator_disabled')
            if not adviser.worker and (not last_recover or time.monotonic() - last_recover >= 5):
                try:
                    adviser.recover()
                except Exception:
                    adviser.stop('recovery_error')
                last_recover = time.monotonic()
            for key, (proc, row, start, sid, workers) in list(active.items()):
                elapsed = time.monotonic() - start
                if proc.poll() is None and elapsed < opt.node_seconds:
                    continue
                terminate(proc)
                del active[key]
                with db:
                    db.execute('UPDATE spend SET finished=?,seconds=? WHERE id=?',
                               (time.time(), time.monotonic()-start, sid))
                if proc.returncode or elapsed >= opt.node_seconds:
                    quarantine(db, key, 'timeout' if elapsed >= opt.node_seconds else 'study_or_audit_failed')
                else:
                    try:
                        finish(db, root, row)
                    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
                        quarantine(db, key, type(exc).__name__)
            adviser.tick(launch=not paused)
            budget_stop = None
            if not paused:
                candidates = ready(db)
                for pos, row in enumerate(candidates):
                    # Do not let an optional comparison occupy a slot needed by
                    # the next independent campaign in the precommitted baseline.
                    if not row['id'].startswith('base') and db.execute(
                            "SELECT 1 FROM runs WHERE plan LIKE 'base%' AND state IN ('ready','running')"
                    ).fetchone():
                        break
                    free = opt.jobs - sum(item[-1] for item in active.values())
                    if free <= 0:
                        break
                    key = row['id']
                    if row['starts'] >= 3:
                        quarantine(db, key, 'restart_limit')
                        continue
                    if shutil.disk_usage(root).free < opt.min_free_mb * 1024**2:
                        budget_stop = 'disk_reserve'
                        break
                    spent = db.execute("""SELECT coalesce(sum(workers*seconds),0)
                        FROM spend WHERE finished>=? OR finished IS NULL""",
                                       (time.time()-86400,)).fetchone()[0]
                    affordable = int((opt.daily_seconds-spent)//opt.node_seconds)
                    if affordable < 1:
                        budget_stop = 'daily_worker_seconds'
                        break
                    workers = min(affordable, max(1, free//(len(candidates)-pos)))
                    try:
                        args = command(db, root, row, workers)
                    except (ValueError, KeyError, TypeError):
                        quarantine(db, key, 'plan_drift')
                        continue
                    with db:
                        db.execute("UPDATE runs SET state='running',starts=starts+1 WHERE id=?", (key,))
                        sid = db.execute('INSERT INTO spend VALUES(NULL,?,?,?,?,NULL)',
                                         (key, time.time(), opt.node_seconds, workers)).lastrowid
                        event(db, 'started', key, workers=workers)
                    try:
                        with (root/'logs'/f'{key}.log').open('ab') as log:
                            proc = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL,
                                                    stdout=log, stderr=subprocess.STDOUT,
                                                    start_new_session=True, pass_fds=(lock.fileno(),))
                        active[key] = (proc, row, time.monotonic(), sid, workers)
                    except OSError:
                        with db:
                            db.execute('UPDATE spend SET finished=?,seconds=0 WHERE id=?', (time.time(), sid))
                        quarantine(db, key, 'launch_failed')
            if not active and not adviser.worker:
                if budget_stop or paused:
                    with db:
                        event(db, 'paused', reason=budget_stop or 'operator')
                    break
                pending = adviser.profile and db.execute(
                    "SELECT 1 FROM requests WHERE state IN ('queued','active')").fetchone()
                if not ready(db) and not pending:
                    break
            time.sleep(.15)
    finally:
        for proc, *_ in active.values():
            terminate(proc)
        if adviser.worker:
            adviser.stop()
        with db:
            if active:
                db.execute("UPDATE runs SET state='ready' WHERE state='running'")
            event(db, 'cancelled' if cancelled else 'stopped')
    counts = dict(db.execute('SELECT state,count(*) FROM runs GROUP BY state'))
    print('CPU studies', counts, 'consultations',
          dict(db.execute('SELECT state,count(*) FROM requests GROUP BY state')))
    if cancelled or counts.get('ready'):
        return 2
    return int(bool(counts.get('quarantined') or counts.get('blocked')))
