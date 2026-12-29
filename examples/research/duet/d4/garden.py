"""Common garden of inherited controllers. Assay only, no new founders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import time

from . import run as r
from .histories import HISTORIES, TESTS
from .subjects import sample
from .subjects_audit import decode

COLS = ('ticks alive energy health earned lost paid travel moves attack_attempts risk '
        'gathers bad good feedback negative altered first_action first_change').split()
MODES = ('intact', 'latest')


def one(exe, parent, row):
    seed, history = row['seed'], row['history']
    folder = parent/f'{seed}-{history}'
    frame = (folder/'entry').read_bytes()
    r.require(sha256(frame).hexdigest() == row['sha256'] and
              r.digest(folder/'entry.prior') == row['prior'], 'parent mismatch')
    roster = sample(frame, seed, int(row['active']))
    donor = decode(frame)
    sites = sorted(range(1024), key=lambda s: sha256(f'd4/garden/v1/{seed}/{s}'.encode()).digest())[:4]
    payload = ' '.join(map(str, sites))+'\n'+''.join(f'{j} {uid}\n' for j, uid in roster)
    raw = subprocess.check_output([exe, folder/'entry', seed, row['field']], input=payload.encode(),
                                  timeout=120)
    lines = iter(raw.splitlines())
    records = []
    for rank, (slot, uid) in enumerate(roster):
        width = len(donor[slot][1])
        for fixture, site in enumerate(sites):
            nums = iter(map(int, next(lines).split()))
            r.require([next(nums) for _ in range(6)] == [rank, slot, uid, width, fixture, site], 'order')
            for code in (0, 3, 4):
                for i, mode in enumerate(MODES):
                    r.require((next(nums), next(nums)) == (code, i), 'trial pairing')
                    x = {name: next(nums) for name in COLS}
                    t, e, a = x['ticks'], x['energy'], x['alive']
                    r.require(0 < t <= 192 and (not a or t == 192) and a == (e > 0 and x['health'] > 0)
                              and e == 30+x['earned']-x['lost']-x['paid']-x['travel']
                              -x['gathers']-x['attack_attempts'] and 0 <= x['risk'] <= t and
                              0 <= x['negative'] <= x['feedback'] <= x['bad']+x['good'] <= x['gathers']
                              and 2*x['moves'] <= x['travel'] <= 6*x['moves'], 'physical ledger')
                    if not i:
                        r.require(not x['altered'] and x['first_change'] == -1, 'intact')
                        base = x
                    elif x['first_change'] == -1:
                        r.require(dict(x, altered=0) == base, 'unchanged actions')
                    else:
                        r.require(0 < x['first_change'] < min(t, base['ticks']) and x['altered']
                                  and x['first_action'] == base['first_action'], 'first divergence')
                    records.append(dict(seed=seed, field=row['field'], history=history, rank=rank,
                                        slot=slot, uid=uid, width=width, fixture=fixture, site=site,
                                        test=TESTS[code], mode=mode, **x, net=e-30, living_energy=e*a))
            r.require(next(nums, None) is None, 'extra trial')
    r.require(len(roster) == 8 and next(lines, None) is None, 'roster coverage')
    return records, sha256(raw).hexdigest()


def summarize(rows, mode):
    trials = [x for x in rows if x['mode'] == mode]
    # One row per test in each subject-site triple, checked in one().
    groups = [trials[i:i+3] for i in range(0, 96, 3)]
    result = {k: trials[0][k] for k in ('seed', 'field', 'history', 'mode')}
    for name, threshold in [('alive', 0), ('gained', 30)]:
        wins = [g[0]['site'] for g in groups if all(x['living_energy'] > threshold for x in g)]
        covered = set.intersection(*({x['site'] for x in trials if x['test'] == TESTS[c] and
                                      x['living_energy'] > threshold} for c in (0, 3, 4)))
        result.update({name+'_all': len(wins), name+'_same_sites': len(set(wins)),
                       name+'_mixed_sites': len(covered)})
    for c in (0, 3, 4):
        result[TESTS[c]] = sum(x['alive'] for x in trials if x['test'] == TESTS[c])
    result['changed'] = sum(x['first_change'] >= 0 for x in trials)
    for k in 'ticks alive living_energy net paid travel moves gathers feedback negative'.split():
        result[k] = sum(x[k] for x in trials)
    return result


def run(parent, work, cohort, jobs):
    ledger = r.HERE/'data'/cohort/'histories/histories.csv'
    r.require(not work.is_relative_to(r.REPO) and r.digest(parent/'histories.csv') == r.digest(ledger),
              'work or cohort')
    with ledger.open() as f:
        tasks = [x for x in csv.DictReader(f) if x['test'] == 'development' and int(x['active'])]
    seeds = list(dict.fromkeys(x['seed'] for x in tasks))
    r.require(len(seeds) == (5 if cohort == 'pilot' else 26) and
              [(x['seed'], x['history']) for x in tasks] == [(s, h) for s in seeds for h in HISTORIES]
              and all(x['ticks'] == '57600' and x['status'] == 'observed' for x in tasks)
              and len({(x['seed'], x['field']) for x in tasks}) == len(seeds), 'entry coverage')
    work.mkdir(parents=True)
    receipt = dict(parent=r.digest(ledger), jobs=jobs, driver=r.digest(Path(__file__)),
                   design=r.digest(r.HERE/'GARDEN.md'))
    for mode in ('main', 'alt'):
        start = time.monotonic()
        exe = r.build(work, mode, 'garden.cpp')
        launch = time.monotonic()
        with ThreadPoolExecutor(jobs) as pool:
            batches = list(pool.map(lambda x: one(exe, parent, x), tasks))
        receipt[mode] = dict(binary=r.digest(exe), sources=r.digest(exe.with_suffix('.sources')),
                             build_seconds=launch-start, elapsed=time.monotonic()-launch)
        if mode == 'main':
            expected = batches
            r.table(work/'garden.csv', [x for rows, _ in batches for x in rows])
            r.table(work/'founders.csv', [summarize(rows, m) for rows, _ in batches for m in MODES])
        else:
            r.require(batches == expected, 'replay drift')
    receipt.update(sha256=r.digest(work/'garden.csv'), founders=r.digest(work/'founders.csv'),
                   native=[digest for _, digest in batches],
                   decisions=sum(x['ticks'] for rows, _ in batches for x in rows))
    r.emit(work/'receipt.json', receipt)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('--jobs', choices=range(1, 4), type=int, default=3)
    a = cli.parse_args()
    run(a.parent, a.work.resolve(), a.cohort, a.jobs)
