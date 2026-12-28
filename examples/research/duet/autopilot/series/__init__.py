"""Finite local queues of disjoint paired investigations. No review can enqueue work."""
from pathlib import Path
import fcntl
import os
import signal
import subprocess
import sys
import time

from campaign import TAGS, pair
from coordinator.mission import read, status
from prospect.build import ROOT, sha
from prospect.panel import fixed_file
from prospect.sim import encode, require
from reliability import Journal


def design(first, size, index, pairs, extra_cap, max_ticks=None):
    """Set immutable work bounds for every pair before opening any output."""
    require(type(pairs) is int and 1 <= pairs <= 500, 'invalid pair count')
    a = pair(first, size, index, extra_cap)
    pair(first + (pairs-1)*2*size, size, index + (pairs-1)*2, extra_cap)
    ceiling = 2 * (size * 57600 + (size*2 + extra_cap) * 14400)
    if max_ticks is None:
        max_ticks = ceiling * pairs
    require(type(max_ticks) is int and max_ticks >= ceiling * pairs, 'insufficient tick budget')
    sources = [ROOT/'campaign.py', Path(__file__).resolve()]
    for folder in ('desk', 'finder', 'crosscheck'):
        sources.extend(sorted(p for p in (ROOT/folder).iterdir()
                              if p.suffix in ('.py','.js','.html','.md') and
                              not p.name.startswith(('test_','dom_test','check_page','README'))))
    return dict(schema='duet.series/1', first=first, size=size, index=index,
                pairs=pairs, extra_cap=extra_cap, max_ticks=max_ticks,
                reserve_per_pair=ceiling, founders=2*size*pairs, template=a,
                program=sha(encode({str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in sources})))


def plan_at(d, ordinal):
    require(type(ordinal) is int and 0 <= ordinal < d['pairs'], 'invalid ordinal')
    return pair(d['first'] + ordinal*2*d['size'], d['size'], d['index']+2*ordinal, d['extra_cap'])


def init(base, d):
    base.mkdir(exist_ok=True, parents=True)
    fd = os.open(base, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any(base.iterdir()), 'choose a new series directory')
        fixed_file(base/'series.json', encode(d)+b'\n', False)
    finally:
        os.close(fd)


def load(base):
    d = read(base/'series.json')
    expected = design(*(d[k] for k in ('first','size','index','pairs','extra_cap','max_ticks')))
    require(encode(d) == encode(expected), 'series configuration or software changed')
    return d


def name(i):
    return 'pair-%04d' % (i+1)


def progress(base):
    d = load(base)
    out = []
    for i in range(d['pairs']):
        p = base/name(i)
        counts = {k:status(p/k)['saved'] if (p/k/'mission.json').exists() else 0 for k in TAGS}
        out.append(dict(pair=p.name, saved=counts, receipt_present=(p/'review/receipt.json').is_file()))
    return dict(pairs=out, verified=False)


def invoke(argv, deadline):
    """Isolate a campaign so a timed pause stops its worker descendants too."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('wall-time budget reached')
    with subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL) as child:
        try:
            rc = child.wait(timeout=None if deadline is None else max(0, deadline-time.monotonic()))
        except BaseException as exc:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError('wall-time budget reached') from exc
            raise
        if rc:
            raise RuntimeError(f'campaign failed with return code {rc}')


def dispatch(path, plan, jobs, deadline, audit=False):
    if path.exists():
        require(path.is_dir() and not path.is_symlink(), 'invalid pair directory')
    source = path/'campaign.json'
    if (not audit and not source.exists() and path.is_dir() and
            {item.name for item in path.iterdir()} == {'campaign.partial'}):
        partial = path/'campaign.partial'
        raw = encode(plan)+b'\n'
        require(not partial.is_symlink() and partial.is_file() and raw.startswith(partial.read_bytes()),
                'unexpected partial pair plan')
        fixed_file(source, raw, False)
    if source.is_file():
        require(encode(read(source)) == encode(plan), 'unexpected campaign in output folder')
        args = ['audit' if audit else 'resume', path]
    else:
        require(not audit and (not path.exists() or not any(path.iterdir())), 'missing pair plan')
        a = plan['missions']['D']
        args = ['start', path, '--first', a['first'], '--size', a['starts'],
                '--index', a['index'], '--extra-cap', a['extra_cap']]
    if not audit:
        args += ['--jobs', jobs]
    invoke([sys.executable,'-B',str(ROOT/'campaign.py'),*map(str,args)], deadline)


def receipt(path, plan, limit):
    review = path/'review'
    manifest = read(review/'receipt.json')
    require(encode(manifest['plans']) == encode(plan), 'pair receipt belongs to a different plan')
    require(set(manifest['files']) == {'book.json','Investigator.html','Review.md','audit.json','brief.json'},
            'unexpected review membership')
    for key, info in manifest['files'].items():
        raw = (review/key).read_bytes()
        require(info == dict(bytes=len(raw), sha256=sha(raw)), 'review artifact changed')
    total = read(review/'audit.json')['aggregate']
    require(total['distinct_founders'] == sum(m['starts'] for m in plan['missions'].values()),
            'incomplete founder count')
    require(type(total['measured_ticks']) is int and 0 <= total['measured_ticks'] <= limit,
            'measured work exceeded its upper bound')
    return dict(sha256=sha((review/'receipt.json').read_bytes()), revision=manifest['book_revision'],
                ticks=total['measured_ticks'], branches=total['challenge_arms'],
                founders=total['distinct_founders'], decisions=total['measured_decisions'])


def process(base, jobs=4, seconds=None, audit=False, batch=None):
    require(type(jobs) is int and 1 <= jobs <= 16, 'invalid worker count')
    require(seconds is None or type(seconds) is int and seconds > 0, 'invalid time limit')
    require(batch is None or not audit and type(batch) is int and batch >= 1, 'invalid batch')
    deadline = None if seconds is None else time.monotonic()+seconds
    d = load(base)
    limit = d['reserve_per_pair']
    saved = []
    with Journal(base/'operations', d, d['max_ticks'], readonly=audit) as log:
        expected = [name(i) for i in range(d['pairs'])]
        require(log.keys() == expected[:len(log.keys())] and
                log.pending() in ([], expected[len(log.keys()):len(log.keys())+1]), 'unexpected task order')
        remaining = batch
        for i,key in enumerate(expected):
            path = base/key
            plan = plan_at(d, i)
            cached = key in log.keys()
            if not cached and remaining == 0:
                break
            def work():
                dispatch(path, plan, jobs, deadline)
                return receipt(path, plan, limit)
            try:
                result = log.run(key, limit, expected[i-1:i] if i else [],
                                 'Complete and audit a fixed pair of disjoint founder blocks',work)
            except TimeoutError:
                if deadline is None or time.monotonic() < deadline:
                    raise
                break
            if audit:
                dispatch(path, plan, jobs, deadline, audit=True)
            require(result == receipt(path, plan, limit), 'cached review no longer matches journal')
            if not cached and remaining is not None:
                remaining -= 1
            saved.append(dict(pair=key, **result))
        done = len(saved) == d['pairs']
        summary = dict(complete=done, reviewed=saved, completed_tick_ceiling=log.used,
                       pending_tick_ceiling=d['max_ticks']-log.remaining-log.used,
                       pending=log.pending(), free_ticks=log.remaining, interruptions=len(log.failures()),
                       measured_ticks=sum(x['ticks'] for x in saved))
        if done:
            fixed_file(base/'index.json', encode(summary)+b'\n', audit)
        return summary
