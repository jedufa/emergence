"""Audit identical starts, changed payment and exact responses of every final table."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from . import generate as g
from .. import assay as a, report as r, ledger as l
from ..controls import alternatives

ARMS = r.ARMS[:2]


def reachable(t):
    """Breadth first over all legal *signed* completions, ignoring mortality.

    Values are shortest prefixes by number of signed events. Store gap length,
    cue column and successful gathering. At each reached state the next gap
    may be zero through five. At birth only zero is possible.
    """
    prefixes, todo = {}, [(0, ())]
    for u, path in todo:
        for pause in range(6 if path else 1):
            v = u
            for _ in range(pause):
                v = t[v][1][1]
            for k in (0,2):
                take, lo, hi = t[v][k]
                for rise,w in enumerate((lo,hi) if take else (lo,)):
                    if w not in prefixes:
                        p = (*path, (pause,k,rise))
                        prefixes[w] = p
                        todo.append((w,p))
    return prefixes


def traits(code):
    t = l.archive.machine(code, True)
    reachable_states = reachable(t)
    count = [a.gradient(t,k) for k in a.SIGNS]
    flags = [a.gradient(t,k,u) for u in reachable_states for k in a.SIGNS]
    return dict(order=bool(a.masks(t,gain=9)[0]), calibrated=bool(a.masks(t,a.CALIBRATED,9)[0]),
                birth=any(count), birth_full=31 in count, later=any(flags), later_full=31 in flags,
                both_full=all(any(a.gradient(t,k,u)==31 for u in reachable_states) for k in a.SIGNS))


def census(raw, ids):
    hits = io.StringIO()
    w = csv.writer(hits,lineterminator='\n')
    w.writerow(['pool','arm','code','occupants','draw','traits'])
    out = {}
    for j,name in enumerate(ARMS):
        n = Counter()
        for i in ids:
            row = raw[i,j]
            found = set()
            for code,weight in sorted(row['hist'].items()):
                n['genomes'] += 1
                n['bodies'] += weight
                yes = [k for k,v in traits(code).items() if v]
                if yes:
                    w.writerow([i,name,code,weight,int(code==row['code']),'+'.join(yes)])
                for key in yes:
                    found.add(key)
                    n[key+'_genomes'] += 1
                    n[key+'_bodies'] += weight
                    n[key+'_draws'] += int(code==row['code'])
            for key in found:
                n[key+'_pools'] += 1
        out[name] = dict(n)
    return hits.getvalue(), out


def warm(folder):
    h = sha256()
    for part in sorted(folder.glob('*.txt')):
        for line in part.read_bytes().splitlines(keepends=True):
            if not line.startswith(b'b '):
                h.update(line)
    return h.hexdigest()


def measure(repeat=False,write=False):
    base, ids, lives = r.batch(repeat)
    root = g.HERE/'repeat' if repeat else g.HERE
    folder = root/'ledger'
    orig = warm(base/'ledger')
    a.check(warm(folder)==orig, 'warmup mismatch')
    raw = l.read(folder, ids, rich=True)
    old = l.read(base/'ledger',ids)
    for key in raw:
        for field in ('start','initial'):
            a.check(raw[key][field] == old[key][field], 'handoff')
    text, records = r.assess(raw,ids,lives,ARMS,gain=9)
    r.save(root/'assessment.csv', text, write)
    result = r.aggregate(records,ids,ARMS)
    hits, counts = census(raw, ids)
    r.save(root/'hits.csv', hits, write)
    result.update(pools=len(ids),lives=len(lives),scheduled=sum(map(len,lives)),warm_sha256=orig,
                  survey=counts, rivals={k:a.play(t,lives,9)[:2] for k,t in alternatives()},
                  census_sha256=sha256(b''.join(
                      p.read_bytes() for p in sorted(folder.glob('*.txt')))).hexdigest(),
                  population={name:{k:sum(raw[i,j][k] for i in ids) for k in r.SUM}
                              for j,name in enumerate(ARMS)})
    r.save(root/'results.json', result, write)
    print(result['primary'])
    for k,row in result['totals'].items():
        print(k,result['population'][k]['extinct'],row,counts[k])
    for k in ['pass','net']:
        print(k,result['contrasts']['exposed_minus_matched'][k])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    measure(args.repeat,args.write)
