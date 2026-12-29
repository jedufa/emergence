"""Check intervention coverage against the complete unfiltered panel."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from . import run as r
from .follow import read, NAMES
from .histories import HISTORIES, TESTS, COLS
from .subjects import TRIALS


def rows(path):
    with path.open() as src:
        reader = csv.DictReader(src, strict=True)
        names = reader.fieldnames or []
        r.require(names and len(set(names)) == len(names), 'missing or repeated columns')
        records = list(reader)
        r.require(all(None not in x and None not in x.values() for x in records), 'ragged row')
        return records


def bits(xs, k='active'):
    return sum(int(x[k]) > 0 for x in xs)


def contrasts(ordered, control, key):
    delta = [int(x[key])-int(y[key]) for x, y in zip(ordered, control, strict=True)]
    return dict(higher=sum(d > 0 for d in delta), lower=sum(d < 0 for d in delta),
                tied=delta.count(0), total=sum(delta))


def challenges(parent, folder):
    records = rows(folder/'challenges.csv')
    entrants = {(x['seed'], x['arm']): x for x in parent if int(x['entry_active'])}
    expected = [(s, a, t) for s, a in entrants for t in
                (NAMES if a in ('hidden', 'combined') else NAMES[:5])]
    r.require([(x['seed'], x['arm'], x['trial']) for x in records] == expected, 'challenge coverage')
    for x in records:
        root = entrants[x['seed'], x['arm']]
        if x['trial'] == 'sham':
            r.require((x['sha256'], x['prior_sha256'], x['active'], x['births']) ==
                      (root['normal_sha256'], root['normal_prior_sha256'], root['active'],
                       root['challenge_births']), 'sham record')
        r.require(x['field'] == root['field'] and (not int(x['active']) or int(x['ticks']) == 14400),
                  'challenge identity')
    result = {}
    for a in r.ARMS:
        subset = [x for x in records if x['arm'] == a]
        if not subset:
            continue
        def cases(t):
            return [x for x in subset if x['trial'] == t]
        baseline = cases('sham')
        for x in subset:
            r.require(x['hazards'] == next(y['hazards'] for y in baseline if x['seed'] == y['seed']),
                      'hazard budget')
        result[a] = dict(entrants=len(baseline), trials={})
        for t in NAMES:
            current = cases(t)
            if not current:
                continue
            control = cases(t.removesuffix('_latest')) if t.endswith('_latest') else baseline
            result[a]['trials'][t] = dict(survived=bits(current),
                rescued=sum(int(x['active']) > 0 == int(y['active']) for x, y in zip(current, control)),
                lost=sum(int(y['active']) > 0 == int(x['active']) for x, y in zip(current, control)),
                median_ticks=median(int(x['ticks']) for x in current),
                births=sum(int(x['births']) for x in current),
                changed_scores=sum(int(x['altered']) for x in current))
    return result


def individuals(parent, folder):
    people, probes = rows(folder/'subjects.csv'), rows(folder/'signed.csv')
    members = {(x['seed'], x['arm']): min(8, int(x['entry_active'])) for x in parent}
    r.require(len(people) == sum(members.values())*len(TRIALS) and
              len(probes) == sum(members.values()), 'subject count')
    seen = set()
    for i, p in enumerate(probes):
        uid = p['seed'], p['arm'], p['uid']
        members[uid[:2]] -= 1
        batch = people[i*len(TRIALS):(i+1)*len(TRIALS)]
        r.require(uid not in seen and tuple(x['trial'] for x in batch) == TRIALS
                  and all((x['seed'], x['arm'], x['uid']) == uid for x in batch), 'UID coverage')
        seen.add(uid)
        left, right = batch[:2]
        r.require({**left, 'trial': 'sham'} == right and
                  sum(int(x['ticks']) for x in batch) == int(p['decisions']), 'individual sham')
    r.require(not any(members.values()), 'sampling omissions')
    result = {}
    for a in r.ARMS:
        subjects = [x for x in people if x['arm'] == a]
        tests = [x for x in probes if x['arm'] == a]
        if not tests:
            continue
        baseline = [x for x in subjects if x['trial'] == 'intact']
        result[a] = dict(sample=len(baseline), origins=len({x['seed'] for x in tests}), probes={
            k: sum(int(x[k]) for x in tests) for k in ('opportunities', 'raw_state', 'signs',
            'private_scores', 'private_choice', 'current_choice', 'joint_choice')}, trials={})
        for t in TRIALS:
            group = [x for x in subjects if x['trial'] == t]
            result[a]['trials'][t] = dict(alive=bits(group, 'alive'),
                living_energy=sum(int(x['living_energy']) for x in group),
                changed=sum(int(x['first_change']) >= 0 for x in group),
                moving=bits(group, 'moves'), exposed=bits(group, 'spoiled'),
                alive_delta=contrasts(group, baseline, 'alive'),
                energy_delta=contrasts(group, baseline, 'living_energy'))
    return result


def check_history(x, root):
    """The native prior frame stores one UID and age per living agent, even at age zero."""
    develop = x['test'] == 'development'
    early = not int(root['at4800'])
    r.require(x['status'] == ('lost_before_fork' if early else 'observed'), 'history status')
    if early:
        r.require(develop and all(x[k] == root[k] for k in COLS)
                  and (x['sha256'], x['prior']) == (root['entry_sha256'], root['entry_prior_sha256']),
                  'copied early loss')
    end = 57600 if develop else 14400
    counts = [int(x[k]) for k in COLS]
    ticks, active, decisions, births, risk, gathers, earned, lost, paid = counts
    r.require(min(counts) >= 0 and 0 < ticks <= end and active <= 512
              and (not active or ticks == end) and (not develop or (ticks <= 4800) == early)
              and ticks <= decisions <= 512*ticks and 2*births <= decisions and paid <= decisions
              and risk <= decisions and gathers <= decisions and earned+lost <= 7*gathers
              and lost <= 7*risk and earned <= 7*(decisions-risk), 'history counters')
    for digest in (x['sha256'], x['prior']):
        r.require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'frame digest')
    r.require((x['prior'] == r.sha256(b'').hexdigest()) == (active == 0), 'prior frame occupancy')


def check_reference(xs, root):
    for test, frame, occupancy in [('development', 'entry', 'entry_active'), ('return', 'normal', 'active')]:
        if test in xs:
            x = xs[test]
            r.require((x['sha256'], x['prior'], x['active']) ==
                      (root[frame+'_sha256'], root[frame+'_prior_sha256'], root[occupancy]),
                      'stationary replay')
    after = xs.get('return', {})
    for k in ('ticks', 'births'):
        r.require(int(after.get(k, 0)) == int(root['challenge_'+k]), 'return phase counters')
    for k in COLS:
        if k != 'active':
            r.require(int(xs['development'][k])+int(after.get(k, 0)) == int(root[k]),
                      'stationary accounting '+k)


def histories(parent, folder):
    records = rows(folder/'histories.csv')
    roots = {x['seed']: x for x in parent if x['arm'] == 'combined'}
    groups = {h: {} for h in HISTORIES}
    for x in records:
        seed, h, k = x['seed'], x['history'], x['test']
        r.require(seed in roots and h in groups and x['field'] == roots[seed]['field']
                  and k in TESTS.values(), 'history identity')
        check_history(x, roots[seed])
        cases = groups[h].setdefault(seed, {})
        r.require(k not in cases, 'duplicate history')
        cases[k] = x
    receipt = json.loads((folder/'receipt.json').read_text())
    r.require(receipt['design'] == r.digest(r.HERE/'HISTORIES.md'), 'history protocol')
    for col, key in [('ticks', 'physical_ticks'), ('decisions', 'decisions')]:
        r.require(sum(int(x[col]) for x in records if x['status'] == 'observed') == receipt[key],
                  'executed '+key)
    for h, group in groups.items():
        r.require(group.keys() == roots.keys(), 'lost origin')
        for s, xs in group.items():
            r.require('development' in xs and list(xs) ==
                      (list(TESTS.values()) if int(xs['development']['active']) else ['development']),
                      'transfer coverage')
            if h == 'fixed':
                check_reference(xs, roots[s])
    def passed(xs, key):
        if key == 'all':
            return len(xs) == 4 and bits(xs.values()) == 4
        return key in xs and int(xs[key]['active']) > 0
    return {h: {key: dict(assigned=len(group),
            occupied=sum(passed(xs, key) for xs in group.values()),
            wins=sum(passed(group[s], key) and not passed(groups['fixed'][s], key) for s in group),
            losses=sum(not passed(group[s], key) and passed(groups['fixed'][s], key) for s in group))
            for key in (*TESTS.values(), 'all')} for h, group in groups.items()}


def audit(parent, cohort, folder, kind):
    assignments, report = read(parent, cohort)
    receipt = json.loads((folder/'receipt.json').read_text())
    r.require(receipt['parent'] == report['results_sha256'], 'provenance')
    return {'challenge': challenges, 'individuals': individuals,
            'histories': histories}[kind](assignments, folder)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('folder', type=Path)
    cli.add_argument('kind', choices=('challenge', 'individuals', 'histories'))
    a = cli.parse_args()
    print(json.dumps(audit(a.parent, a.cohort, a.folder, a.kind), indent=2))
