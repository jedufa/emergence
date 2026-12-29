"""Audit latest-fixed private energy contrasts under intact rapid scattered rotation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import re
from pathlib import Path
import subprocess
import time

from . import audit, run as r
from .subjects_audit import length, sign

# Frozen driver used by the first discovery and replication CPU builds.
ORIGINAL = 'f8cc992564f6d6bd5d54eebdc09076b5424bc5301cf220befe92acba7ea62ec2'
KEYS = 'seed field shift'.split()
COUNTS = ('sampled meals eligible zero_width silent changed different gain loss gain_other '
          'loss_other omitted_gain omitted_loss move_gain move_loss levels level_gain level_loss').split()
END = 'ticks active decisions births paid'.split()
SPOT = ('shift phase tick slot uid age width current debit signed_food actual directional '
        'gain omission loss').split()


def inputs(source, cohort):
    expansion = cohort.startswith('b') and cohort[1:].isdigit()
    r.require(expansion or cohort in ('discovery', 'replication'), 'cohort')
    plan = r.HERE/('expansion' if expansion else 'reservations')/cohort
    spec = r.assist.load(plan/'spec.json')
    r.assist.verify(plan, spec)
    layout = 'rotating_scattered'
    assigned = [(x['seed'], x['field']) for x in audit.rows(plan/'assignments.csv')
                if x['arm'] == (layout if expansion else 'combined')]
    path = source/('results.csv' if expansion else 'structure.csv')
    ref = json.loads((source/'receipt.json').read_text())
    r.require(r.digest(path) == ref['results_sha256' if expansion else 'results'], 'source receipt')
    roots = [x for x in audit.rows(path) if x['arm' if expansion else 'layout'] == layout]
    r.require(assigned and [(x['seed'], x['field']) for x in roots] == assigned, 'assignment order')
    for x in roots:
        active, ticks = int(x['entry_active']), int(x['challenge_ticks'])
        r.require(0 <= active <= 512 and 0 <= ticks <= 14400 and bool(active) == bool(ticks)
                  and (x['entry_prior_sha256'] == r.sha256(b'').hexdigest()) == (not active),
                  'entry status')
    return path, roots


def spot(seed, values):
    x = dict(zip(SPOT, values[:len(SPOT)], strict=True))
    tail = values[len(SPOT):]
    n = x['width']
    r.require(0 <= n <= 6 and len(tail) == length(n)+n+28, 'spot shape')
    return dict(seed=seed, **x, bases=tail[:length(n)], prior=tail[length(n):-28],
                ordinary=tail[-28:-21], private=[tail[-21:-14],tail[-14:-7],tail[-7:]])


def replay(x):
    """From raw allelic sums, two-step prehistory and ordinary motor scores."""
    n, b = x['width'], x['bases']
    def step(state, v):
        return [max(-1023, min(1023, sign(b[length(i)])*v + sum(
                sign(b[length(i)+9+2*j])*state[j] for j in range(i+1)))) for i in range(n)]
    e, c, k = x['current'], x['debit'], abs(x['signed_food'])
    r.require(c in (1, 2) and c < k <= 7 and 1 <= e+c-k and e+c+k <= 1023, 'spot range')
    for idx, name in enumerate(('gain', 'omission', 'loss')):
        h = step(step(x['prior'], e+c+(idx-1)*k), e)
        private = [96*sum(sign(h[i])*b[length(i)+2+a] for i in range(n)) for a in range(7)]
        scores = [p+q for p, q in zip(private, x['ordinary'], strict=True)]
        r.require(private == x['private'][idx] and scores.index(max(scores)) == x[name], 'spot readout')
    known = n >= 2 and not b[9] and not b[21] and sign(b[10]) == -sign(b[0])*sign(b[19]) and (
            b[17]-b[12])*sign(b[10]) > 0
    r.require(known == x['directional'] and x['actual'] == x['gain' if x['signed_food']>0 else 'loss'],
              'spot classification')


def one(exe, work, root):
    seed, field = root['seed'], root['field']
    dest = work/seed
    dest.mkdir()
    with (dest/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, dest, seed, field], timeout=720, stderr=err)
    (dest/'output').write_bytes(raw)
    for name in ('prefix', 'entry', 'entry.prior'):
        r.require(r.digest(dest/name) == root[name.replace('.', '_')+'_sha256'], 'parent frame')
    rows, ends, examples = [], [], []
    for line in raw.decode('ascii').splitlines():
        task, *tail = line.split()
        values = list(map(int, tail))
        if task == 'spot':
            examples.append(spot(seed, values))
        elif task == 'counts':
            rows.append([seed, field, *values])
        else:
            r.require(task == 'end', 'unexpected record')
            frame = dest/str(values[0])
            ends.append([seed, field, *values, r.digest(frame), r.digest(frame.with_suffix('.prior'))])
    return rows, ends, examples


def check(source, cohort, work, receipt_name='receipt.json', *, aggregates=False):
    # Native runs always require the actual example records. A published
    # aggregate can check eligible strata and the recorded digest only.
    path, roots = inputs(source, cohort)
    receipt = json.loads((work/receipt_name).read_text())
    r.require(receipt['driver'] in (ORIGINAL, r.digest(Path(__file__)))
              and receipt['mode'] in ('main','alt') and 1 <= receipt['jobs'] <= 9
              and min(receipt['build_seconds'], receipt['elapsed']) >= 0, 'driver')
    binary = work/receipt['mode']
    for name,file in [('binary',binary),('sources',binary.with_suffix('.sources'))]:
        r.require(re.fullmatch('[a-f0-9]{64}', receipt[name]) and
                  (not file.exists() or receipt[name] == r.digest(file)), 'build identity')
    r.require(receipt['parent'] == r.digest(path) and receipt['design'] == r.digest(r.HERE/'functional.md')
              and receipt['cohort'] == cohort, 'provenance')
    r.require(re.fullmatch('[a-f0-9]{64}', receipt['examples.json']), 'example digest')
    for name in ('functional.csv', 'endpoints.csv')+(() if aggregates else ('examples.json',)):
        r.require(r.digest(work/name) == receipt[name], 'evidence drift')
    entries = [x for x in roots if int(x['entry_active'])]
    rows = audit.rows(work/'functional.csv')
    ends = audit.rows(work/'endpoints.csv')
    results = dict(assigned=len(roots), entrants=len(entries))
    cases = [(x, s) for x in entries for s in ('0','1')]
    for (x, s), y in zip(cases, ends, strict=True):
        r.require([y[k] for k in KEYS] == [x['seed'], x['field'], s] and
                  0 < int(y['ticks']) <= 14400 and (not int(y['active']) or y['ticks']=='14400'), 'case')
        ticks, active, decisions, births, paid = [int(y[k]) for k in END]
        r.require(0 <= active <= 512 and ticks <= decisions <= 512*ticks and
                  0 <= 2*births <= decisions and 0 <= paid <= decisions
                  and all(re.fullmatch('[a-f0-9]{64}',y[k]) for k in ('sha256','prior'))
                  and (y['prior'] == r.sha256(b'').hexdigest()) == (not active), 'endpoint')
        if s == '0':
            r.require(all(y[k] == x[v] for k,v in [('ticks','challenge_ticks'), ('active','active'),
                      ('births','challenge_births'), ('sha256','normal_sha256'), ('prior','normal_prior_sha256')]),
                      'intact drift')
    samples = {(y['seed'],y['shift']):(int(y['ticks'])+3)//19 for y in ends}
    by_key = {}
    groups = [(x, s, p, a) for x, s in cases for p in (0,1) for a in (0,1)]
    for (x,s,p,a), row in zip(groups, rows, strict=True):
        r.require([row[k] for k in KEYS] == [x['seed'], x['field'], s] and
                  (int(row['phase']),int(row['positive'])) == (p,a), 'stratum')
        z = {k:int(row[k]) for k in COUNTS}
        by_key[x['seed'], int(s), p, a] = z
        r.require(min(z.values()) >= 0 and z['zero_width'] <= z['silent'] <= z['eligible']
                  <= z['meals'] <= z['sampled'] and z['gain']+z['loss'] <= z['different']
                  <= z['changed'] <= z['eligible']-z['silent'] and z['levels'] <= z['eligible']
                  and z['level_gain']+z['level_loss'] <= z['levels'], 'contrast counts')
        for d in ('gain','loss'):
            r.require(max(z['level_'+d], z[d+'_other']) <= z[d] and z['omitted_'+d] <= z['eligible']
                      and z['move_'+d] <= z['different'], 'direction')
        if p:
            count = samples[x['seed'],s]
            r.require(count <= z['sampled'] <= 512*count, 'sample window')
        else:
            r.require(z == by_key[x['seed'],0,p,a] and z['sampled'] == int(x['entry_active']), 'entry')
        if a:
            prev = by_key[x['seed'],int(s),p,0]
            r.require(prev['sampled'] == z['sampled'] >= z['meals']+prev['meals'], 'eligibility')
    expected = {(key,kind) for key,z in by_key.items() for kind,n in (
                ('same', z['eligible']-z['different']), ('gain',z['gain']), ('loss',z['loss']),
                ('other',z['different']-z['gain']-z['loss'])) if n}
    if not aggregates:
        spots = json.loads((work/'examples.json').read_text())
        bins = set()
        for x in spots:
            replay(x)
            r.require(0 <= x['slot'] < 512 and x['uid'] > 0 and 2 <= x['age'] <= 511 and
                      0 <= x['width'] <= 6 and len(x['bases']) == length(x['width'])
                      and len(x['prior']) == x['width'], 'example shape')
            key = (x['seed'],x['shift'],x['phase'],int(x['signed_food']>0))
            g,l = x['gain'],x['loss']
            kind = 'same' if g == l else 'gain' if g == 5 else 'loss' if l == 5 else 'other'
            r.require(key in by_key and (key,kind) not in bins and (x['tick']==57600 if not x['phase']
                      else 57600 < x['tick'] < 72000 and x['tick']%19 == 7), 'example order')
            bins.add((key,kind))
        r.require(bins == expected, 'example coverage')
    results['examples'] = len(expected)
    for p,s in [(0,0), (1,0), (1,1)]:
        group = [(k[0],z) for k,z in by_key.items() if k[1:3] == (s,p)]
        forward, reverse = [{seed for seed,z in group if z[d]} for d in ('gain','loss')]
        results[['entry','challenge','shift'][p+s]] = dict(gain_origins=len(forward),
            loss_origins=len(reverse), both=len(forward & reverse), neither=len(entries)-len(forward | reverse),
            totals={k: sum(z[k] for _,z in group) for k in COUNTS if k!='sampled'})
    return results


def run(source, cohort, work, mode, jobs):
    path, roots = inputs(source, cohort)
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'functional.cpp')
    start = time.monotonic()
    rows, ends, examples = [], [], []
    with ThreadPoolExecutor(jobs) as pool:
        for a,b,c in pool.map(lambda x: one(exe, work, x), [x for x in roots if int(x['entry_active'])]):
            rows.extend(a)
            ends.extend(b)
            examples.extend(c)
    for name, head, data in [('functional', [*KEYS,'phase','positive',*COUNTS], rows),
                             ('endpoints', [*KEYS,*END,'sha256','prior'], ends)]:
        with (work/(name+'.csv')).open('x') as out:
            writer = csv.writer(out, lineterminator='\n')
            writer.writerow(head)
            writer.writerows(data)
    r.emit(work/'examples.json', examples)
    r.emit(work/'receipt.json', dict(parent=r.digest(path), cohort=cohort, mode=mode, jobs=jobs,
           sources=r.digest(exe.with_suffix('.sources')), binary=r.digest(exe), driver=r.digest(Path(__file__)),
           design=r.digest(r.HERE/'functional.md'), build_seconds=start-t0, elapsed=time.monotonic()-start,
           **{n:r.digest(work/n) for n in ('functional.csv','endpoints.csv','examples.json')}))
    r.emit(work/'audit.json', check(source, cohort, work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('cohort')
    cli.add_argument('work', type=Path)
    cli.add_argument('--mode', choices=('main','alt'), default='main')
    cli.add_argument('--jobs', choices=range(1,10), type=int, default=2)
    a = cli.parse_args()
    run(a.source.resolve(), a.cohort, a.work.resolve(), a.mode, a.jobs)
