"""Measure the duration of whole-strand access on the unchanged historical record."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .. import run as access
from . import census
from .native import START, STOP, HERE, SOURCE, check, digest, private_work, validate_work

a = access.a
RECEIPT_SHA256 = '0725c7f36287f11d14077d96bc25293b113b966b104bddee54d2f4e81ed2a990'


def observations(folder):
    folder = private_work(folder)
    raw = (folder/'native.json').read_bytes()
    check(digest(raw) == RECEIPT_SHA256, 'observer build or evidence drift')
    meta = json.loads(raw)
    exits = (folder/'exits.txt').read_bytes()
    check(digest(exits) == meta['exits_sha256']
          and digest(SOURCE.read_bytes()) == meta['transmission_sha256'], 'observation drift')
    return meta, exits.splitlines()


def timeline(entry, born, lines):
    changes, deaths, recycled = [], 0, 0
    for tick, line in zip(range(START, STOP+1), lines, strict=True):
        t, size, *dead, reused = map(int, line.split())
        arrivals = sorted(entry) if tick == START else born[tick]
        check(t == tick and 0 <= size <= 512 and 0 <= reused <= min(len(arrivals), len(dead)),
              'boundary clock or reuse')
        check(tick > START or not dead, 'deaths at entry')
        deaths += len(dead)
        recycled += reused
        changes.append((arrivals, dead, size))
    check(deaths == 43771, 'death coverage')
    return changes, deaths, recycled


def verify(work, folder):
    meta, lines = observations(folder)
    data, forms = a.report(validate_work(work))
    check(a.aggregate(data) == json.loads((a.HERE/'summary.json').read_bytes()), 'assembly drift')
    previous = json.loads((access.HERE/'results.json').read_bytes())
    archive = json.loads(SOURCE.read_bytes())
    entry = {u for u, _, _ in archive['entry']}
    enrolled = [forms[u].pair for u, _, _ in archive['entry']]
    experiment = access.Experiment(forms[a.UID].pair)
    # Descendants may share a single original slot or inherit opposite slots
    # from one ancestor. Test both cases before combining different entrants.
    strands = {x for pair in enrolled for x in pair}
    identical = sum(not experiment.cached((x, x)) for x in strands)
    intact = sum(not experiment.cached(a.canonical(p)) for p in enrolled)
    check(access.at_entry(experiment, enrolled) == previous['entry'], 'entry opportunity drift')
    targets = experiment.passing, {experiment.target}
    check(experiment.target in experiment.passing, 'focal controller absent')
    pairs = {u: a.canonical(forms[u].pair) for u in entry}
    born, matches = defaultdict(list), []
    for uid in range(archive['first_child'], len(forms)+1):
        person = forms[uid]
        check(START < person.tick <= STOP, 'frozen birth clock')
        born[person.tick].append(uid)
        pair = pairs[uid] = a.canonical(person.pair)
        check(experiment.cached(pair) == person.code, 'frozen classification drift')
        if not person.code:
            matches.append((uid, person.tick))
    check(matches == [(r['child'], r['tick']) for r in previous['recorded']]
          and len(matches) == 6 and len(pairs) == 512+43746, 'historical matches')
    changes, deaths, reused = timeline(entry, born, lines)
    values = census.census(entry, archive['last'], pairs, targets, {u for u, _ in matches}, changes)
    fields = ['living', 'donors', 'focal_living', 'focal_donors']
    windows = {key: census.duration(START, column)
               for key, column in zip(fields, zip(*values), strict=True)}
    check(windows['donors']['entry'] == previous['entry']['accessible']
          and windows['focal_donors']['entry'] == previous['entry']['exact_pairs'], 'entry mismatch')
    return dict(protocol='duet.access.window.v1', native=meta, plan_sha256=digest((HERE/'PLAN.md').read_bytes()),
                assembly_sha256=data['sha256'], counts_sha256=digest(json.dumps(values).encode()),
                boundaries=len(values), births=43746, deaths=deaths, same_tick_replacements=reused,
                identical_tests=len(strands), identical_passes=identical, entry_intact_passes=intact,
                distinct_passing_pairs=len(experiment.passing), birth_ticks=[t for _, t in matches],
                focal_birth_ticks=[t for u, t in matches if pairs[u] == experiment.target],
                windows=windows, prediction=windows['donors']['last'] < windows['living']['last'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='existing private witness and assembly records')
    cli.add_argument('--observations', type=Path, required=True, help='private membership evidence')
    cli.add_argument('--record', type=Path, help='write aggregate to a fresh path')
    args = cli.parse_args()
    result = verify(args.work, args.observations)
    payload = (json.dumps(result, sort_keys=True, indent=2)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(payload)
    else:
        check(payload == (HERE/'results.json').read_bytes(), 'window drift')
    print(result['boundaries'], 'boundaries matched in both directions.', result['counts_sha256'])
