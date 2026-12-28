"""Reconcile prospective CSV, raw records and window ledgers without simulator imports."""
from __future__ import annotations

import csv
import io
import json
import zlib
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CENSUS = 'living prior curve gap carriers rise fall both only_prior only_gap mixed'.split()
COLUMNS = json.loads((ROOT/'baseline/columns.json').read_bytes())


def expect(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def same(actual, expected, label):
    # Python equality silently equates true, 1 and 1.0.
    expect(encode(actual) == encode(expected), label)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        expect(len(obj) == len(pairs), f'duplicate key in {path.name}')
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def unpack(path):
    d = zlib.decompressobj()
    try:
        raw = d.decompress(path.read_bytes())
    except zlib.error as exc:
        raise ValueError(f'broken compression in {path.name}') from exc
    expect(d.eof and not d.unused_data and not d.unconsumed_tail,
           f'truncated or concatenated record in {path.name}')
    obj = json.loads(raw)
    expect(encode(obj) == raw, f'noncanonical record in {path.name}')
    return obj, sha(raw)


def engine():
    """Rebuild the source identity from the installed native and adapter files."""
    base = ROOT/'baseline'
    files = sorted(p for p in (base/'native').rglob('*') if p.is_file())
    expect(files, 'stage the matching native sources to check provenance')
    h = sha256()
    for path in [*files, base/'engine.py', base/'columns.json',
                 ROOT/'prospect/build.py', ROOT/'prospect/native.cpp']:
        h.update(str(path.relative_to(ROOT)).encode() + b'\0')
        h.update(sha256(path.read_bytes()).digest())
    return h.hexdigest()


def count(x, limit=None):
    expect(type(x) is int and x >= 0 and (limit is None or x <= limit), 'invalid count')
    return x


def windows(start, branch=None, mode=0):
    """Return ticks, decision count and endpoint from all sequential windows."""
    dev = branch is None
    seed = start['seed']
    if dev:
        rows, length, active, offset = start['development'], 2400, 256, 0
        columns = set(COLUMNS[10:])
    else:
        c = start['census']
        expect(c['living'] and set(branch) == {'seed','mode','field','rows'}, 'invalid branch')
        same([branch[k] for k in ('seed','field','mode')], [seed,seed,mode], 'challenge identity')
        rows, length, active, offset = branch['rows'], 3600, c['living'], 57600
        columns = set(COLUMNS)
    expect(len(rows) == (24 if dev else 4), 'incomplete trajectory')
    ticks = decisions = 0
    for part, r in enumerate(rows, 1):
        metadata = dict(phase='source' if dev else ('third' if mode else 'hard'),
                        seed=seed, arm='pool128', duration=2400, prefix=start['prefix'],
                        part=part, start=offset+ticks)
        if not dev:
            metadata.update(source_sha256=start['source_sha256'], field=seed, mode=mode,
                            gap=c['gap'], with_rise=c['rise'], with_fall=c['fall'],
                            joint=c['rise']+c['fall']-c['both'])
        expect(set(r) == columns and all(r[k] == str(v) for k,v in metadata.items()),
               f'wrong window or source at {seed} part {part}')
        n,d,b,a = (count(int(r[k])) for k in ('ticks','decisions','births','active'))
        expect(bool(n) == bool(active) and n <= length and (not a or n == length)
               and n <= d <= 512*n and a <= min(512,active+b) and b <= d//2,
               'inconsistent timeline')
        expect(d == int(r['checked']) and r['paid'] == r['billed'] and r['checks'] == r['audited']
               and b == sum(int(r[k]) for k in ('resting','mixed','gathering'))
               and (dev or mode or not int(r['altered'])), 'window accounts')
        ticks += n
        decisions += d
        active = a
    return ticks, decisions, active


def origin(obs, seed, digest):
    """Reconstruct the complete pre-shock observation and paired outcome row."""
    s = obs['start']
    c, tape = s['census'], s['development']
    expect(s['seed'] == seed and sha(encode(tape)) == s['development_sha256'], 'development identity')
    dev, actions, living = windows(s)
    expect(set(c) == set(CENSUS) and all(count(v,living) <= living for v in c.values())
           and c['living'] == living and bool(living) == bool(s['source_sha256']), 'entry census')
    for token in [s['prefix']] + ([s['source_sha256']] if living else []):
        expect(len(token) == 64 and set(token) <= set('0123456789abcdef'), 'invalid state digest')
    num = sum(int(r['favors'])-int(r['avoids']) for r in tape[-3:])
    den = sum(int(r['probes']) for r in tape[-3:])
    row = dict(seed=seed, **{k:c[k] for k in CENSUS}, response_n=num, response_d=den,
               forecast=int(3*c['carriers'] >= living) if living else None,
               behavioral=int(den > 0 and 4*num >= den) if living else None,
               dev_ticks=dev, dev_decisions=actions, opening_alive=int(tape[0]['active']),
               ordinary_alive=int(tape[1]['active']))
    same(obs['pre_challenge'], row, 'pre-challenge forecast')
    row.update(source=s['source_sha256'], prefix=s['prefix'], end=None, restricted=None,
               changed=None, challenge_ticks=0, challenge_decisions=0, sha256=digest)
    expect(len(obs['branches']) == (2 if living else 0), 'challenge pair coverage')
    if living:
        a,b = obs['branches']
        t1,d1,row['end'] = windows(s,a)
        t2,d2,row['restricted'] = windows(s,b,8)
        row.update(challenge_ticks=t1+t2, challenge_decisions=d1+d2,
                   changed=sum(int(r['altered']) for r in b['rows']))
    return row


def survey(folder, first, n):
    """Compute denominators over all planned starts and retain only intact survivors."""
    expect(count(n,10000) and count(first)+n <= 100000, 'invalid founder block')
    plan = dict(first=first, n=n, start=2251000001, multiplier=15013, arms=[0,8],
                source=engine(), sampler=sha((ROOT/'prospect/survey.py').read_bytes()),
                adapter=sha((ROOT/'prospect/sim.py').read_bytes()))
    same(read(folder/'plan.json'),plan,'survey plan or source drift')
    seeds = [2251000001 + i*15013 for i in range(first,first+n)]
    data = folder/'data'
    expect({p.name for p in data.iterdir()} == {f'{s}.z' for s in seeds}, 'founder coverage')
    out = io.StringIO()
    totals, survivors = Counter(), {}
    prefixes, sources = set(), set()
    for i,seed in enumerate(seeds):
        obs,digest = unpack(data/f'{seed}.z')
        r = origin(obs,seed,digest)
        if not i:
            writer = csv.DictWriter(out,fieldnames=list(r),lineterminator='\n')
            writer.writeheader()
        writer.writerow(r)
        prefixes.add(r['prefix'])
        totals.update(starts=1, world_ticks=r['dev_ticks']+r['challenge_ticks'],
                      agent_decisions=r['dev_decisions']+r['challenge_decisions'])
        if not r['living']:
            totals['extinct_before_challenge'] += 1
            continue
        sources.add(r['source'])
        if r['end']:
            survivors[seed] = obs
        totals.update(entrants=1, survived=bool(r['end']), restricted_survivors=bool(r['restricted']),
                      flagged=r['forecast'], false_alarms=bool(r['forecast'] and not r['end']),
                      misses=bool(r['end'] and not r['forecast']))
    expect(len(prefixes) == n and len(sources) == totals['entrants'], 'repeated founder state')
    expect(out.getvalue().encode() == (folder/'origins.csv').read_bytes(), 'survey table drift')
    keys = ('starts entrants extinct_before_challenge survived restricted_survivors flagged '
            'false_alarms misses world_ticks agent_decisions').split()
    summary = {k:totals[k] for k in keys}
    same(read(folder/'summary.json'),summary,'survey denominators')
    return summary, survivors
