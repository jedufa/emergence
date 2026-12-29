"""Recompute the evidence from every scheduled assignment and each draw."""
import argparse
import csv
from hashlib import sha256
import io
import json

from . import assay as a, generate as g, ledger
from .. import census

ARMS = ('matched', 'exposed', 'slow')
MASKS = ('pass', 'reverse', 'eligible', 'encoded', 'gathered')
HEADER = ['pool','arm','live','draw',*MASKS,*['alt_'+k for k in MASKS],
          'negative','positive','net','alive','good','bad','events']
METRICS = [*MASKS,*['alt_'+k for k in MASKS], 'any_gradient','full_gradient','net','alive']
SUM = ('extinct', 'live', 'births', 'died', 'replaced', 'initial', 'finish', 'net_energy',
       'choices', 'takes', 'bad', 'gaps', 'flips', 'shocks', 'edits', 'proposed',
       'dropped', 'excess', 'high')


def combine(rows):
    for key in METRICS[:-2]:
        if key in rows:
            rows[key] = int(bool(rows[key]))
    rows['any_gradient'] = int(bool(rows['negative'] or rows['positive']))
    rows['full_gradient'] = int(31 in (rows['negative'], rows['positive']))
    return rows


def compare(values):
    plus = sum(v > 0 for v in values)
    minus = sum(v < 0 for v in values)
    return dict(census.paired(plus, minus, len(values)), net=sum(values))


def assess(raw, ids, lives, arms=ARMS, gain=6):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(HEADER)
    records = {}
    for i in ids:
        for j, name in enumerate(arms):
            r = raw[i,j]
            line = (i, name, r['live'], r['code'], *a.score(r['code'], lives, gain))
            writer.writerow(line)
            records[i,j] = combine(dict(zip(HEADER, line, strict=True)))
    return out.getvalue(), records


def aggregate(records, ids, arms=ARMS):
    totals = {name:{k:sum(records[i,j][k] for i in ids) for k in METRICS}
              for j,name in enumerate(arms)}
    contrasts = {}
    for j in (0, 2) if len(arms) == 3 else (0,):
        for occupied in (False, True):
            keep = [i for i in ids if not occupied or (records[i,1]['live'] and records[i,j]['live'])]
            label = 'exposed_minus_'+ARMS[j]+('_both' if occupied else '')
            contrasts[label] = dict(n=len(keep), **{
                k:compare([records[i,1][k]-records[i,j][k] for i in keep]) for k in METRICS})
    base = contrasts['exposed_minus_matched']
    return dict(totals=totals, contrasts=contrasts, primary={
        k:r['net'] > 0 and r['wins'] > r['losses'] and r['p'] < .025
        for k,r in base.items() if k in ('pass','net')})


def batch(repeat=False):
    if repeat:
        return g.HERE/'repeat', g.REPEAT, tuple(a.tapes(48019002, length=224, gap=6))
    return g.HERE, g.IDS, tuple(a.tapes())


def save(path, values, write):
    content = (values if isinstance(values, str) else
               json.dumps(values, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    if write:
        path.write_bytes(content)
    else:
        ledger.check(path.read_bytes() == content, 'recheck '+path.name)


def calculate(repeat=False, write=False):
    root, ids, lives = batch(repeat)
    folder = root/'ledger'
    raw = ledger.read(folder, ids)
    text, records = assess(raw, ids, lives)
    save(root/'assessment.csv', text, write)
    result = aggregate(records, ids)
    result.update(pools=len(ids), lives=len(lives),
                  scheduled=sum(map(len,lives)), tape_sha256=sha256(repr(lives).encode()).hexdigest(),
                  census_sha256=sha256(b''.join(
                      p.read_bytes() for p in sorted(folder.glob('*.txt')))).hexdigest(),
                  population={name:{k:sum(raw[i,j][k] for i in ids) for k in SUM}
                              for j,name in enumerate(ARMS)})
    save(root/'results.json', result, write)
    print(result['primary'])
    for k,row in result['totals'].items():
        print(k,result['population'][k]['extinct'],row)
    for k in ['pass','net']:
        print(k,result['contrasts']['exposed_minus_matched'][k])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--write',action='store_true')
    arguments = p.parse_args()
    calculate(arguments.repeat, arguments.write)
