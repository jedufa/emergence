"""Trace each physical controller strand separately in the frozen challenge."""
import argparse
import csv
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
from statistics import median

from .. import run as parents
from ..run import check, choices, digest, pair_key

HERE = Path(__file__).resolve().parent
PINS = {
    'PLAN.md': '616b13f3ea26aa01a53d0e9c8049c4f8dc602b70915c58115155313c2c853175',
    '../results.json': '332c96f6c816da4737f26971cf92db563a698ad898f547a7229f4c76ed9c9543',
}


def ancestry(data):
    pairs = {uid: (a, b) for uid, a, b in data['entry']}
    donor = {}
    for uid, (x, y) in enumerate(data['donors'], data['first_child']):
        check(x//2 != y//2 and uid not in pairs and x//2 in pairs and y//2 in pairs,
              'invalid donation')
        pairs[uid] = (pairs[x//2][x%2], pairs[y//2][y%2])
        donor[2*uid], donor[2*uid+1] = x, y
    return pairs, donor


def chain(pairs, donor, code):
    """From the last carrier to entry on one uninterrupted physical strand."""
    path = [code]
    while code in donor:
        prev = donor[code]
        check(prev//2 < code//2 and pairs[prev//2][prev%2] == pairs[code//2][code%2],
              'strand continuity')
        path.append(prev)
        code = prev
    return path


def runs(path, flags):
    """Backward count in edges. The endpoint itself adds zero transmissions."""
    check(len(path) == len(flags) and flags[0] and not flags[-1], 'endpoint or entry')
    end = flags.index(False)
    older = next((i for i in range(end+1, len(flags)) if flags[i]), 0)
    return dict(streak=end-1, oldest=path[end-1]//2,
                runs=sum(1 for flag, _ in groupby(flags) if flag), earlier=older)


def forward(donor, flags, final):
    """Independent chronological propagation of runs on both transmitted copies."""
    # Entries are absent from this dictionary. Both matching criteria
    # were checked against all entries before this step.
    state = {}
    for code, prev in donor.items():
        depth, length, episodes, source = state.get(prev, (0, 0, 0, prev))
        match = flags[code//2]
        state[code] = (depth+1, length+1 if match else 0,
                       episodes+int(match and not length), source)
    return [state[2*final+s] for s in (0, 1)]


def measure(uid, trace, family, pairs, donor, entry_cutoff):
    target = pair_key(pairs[uid])

    @lru_cache(maxsize=None)
    def matches(key):
        first = parents.replay(key, trace)
        check(first == choices.divergence(key, trace), 'choice replay')
        return first

    flags = {'pair': {}, 'choice': {}}
    entry_differences = []
    for agent, pair in pairs.items():
        key = pair_key(pair)
        d = matches(key)
        flags['pair'][agent] = key == target
        flags['choice'][agent] = d == 0
        if 2*agent not in donor:
            entry_differences.append(d)
            check(d and key != target, 'entry alternative matched')
    check(max(entry_differences) == entry_cutoff and 16 < entry_cutoff <= len(trace),
          'entry cutoff or exposure')
    expected = {name: forward(donor, criteria, uid) for name, criteria in flags.items()}
    for side in (0, 1):
        path = chain(pairs, donor, 2*uid+side)
        which = 'b' if side else 'a'
        check(path[1]//2 == family['parent_'+which] and
              matches(pair_key(pairs[path[1]//2])) == family['first_'+which],
              'immediate comparison')
        row = dict(uid=uid, side=side, choices=len(trace), entry_cutoff=entry_cutoff,
                   depth=len(path)-1, entry_uid=path[-1]//2, entry_side=path[-1]%2)
        for name, criteria in flags.items():
            present = [criteria[c//2] for c in path]
            events = runs(path, present)
            check(expected[name][side] == (len(path)-1, events['streak']+1,
                                           events['runs'], path[-1]), 'chronological recount')
            row.update({name+'_'+k: v for k, v in events.items()})
            row[name+'_flags'] = ''.join('1' if x else '0' for x in present)
        check(row['pair_streak'] <= row['choice_streak'], 'pair without choices')
        row['copies'] = ' '.join(map(str, path))
        yield row


def summarize(rows, name):
    members = {}
    for r in rows:
        members.setdefault(r['uid'], []).append(r)
    lengths = [max(r[name+'_streak'] for r in group) for group in members.values()]
    return dict(longest=max(lengths), median=median(lengths), at_least_two=sum(x >= 2 for x in lengths),
                at_least_one=sum(x > 0 for x in lengths),
                interrupted=sum(any(r[name+'_earlier'] for r in group) for group in members.values()))


def generate():
    for name, value in PINS.items():
        check(digest((HERE/name).read_bytes()) == value, 'input drift '+name)
    previous = parents.verify()
    data = json.loads(choices.SOURCE.read_bytes())
    pairs, donor = ancestry(data)
    families = {int(r['uid']): {k: int(v) for k, v in r.items()}
                for r in csv.DictReader((parents.HERE/'members.csv').read_text().splitlines())}
    cutoffs = {int(r['uid']): int(r['first_no_match']) for r in
               csv.DictReader((choices.DATA/'individuals.csv').read_text().splitlines())}
    cases = {uid for uid, r in families.items() if r['no_entry']}
    check(cases == {uid for uid, cutoff in cutoffs.items() if cutoff} and len(cases) == 11,
          'unmatched history coverage')
    rows = []
    for path in sorted(choices.DATA.glob('choices-*.txt')):
        for line in path.read_bytes().splitlines():
            uid, age, *values = map(int, line.split())
            if uid in cases:
                check(age == families[uid]['age'] and len(values) == 9*age, 'exposure')
                trace = [(values[i], values[i+1], values[i+2:i+9]) for i in range(0, len(values), 9)]
                rows.extend(measure(uid, trace, families[uid], pairs, donor, cutoffs[uid]))
    check([(r['uid'], r['side']) for r in rows] == [(uid, i) for uid in sorted(cases) for i in (0, 1)],
          'path coverage')
    paths = choices.table(rows)
    report = dict(protocol='duet.pairing.persistence.v1', inputs=PINS, seed=previous['seed'],
                  cases=len(cases), paths=len(rows), paths_sha256=digest(paths),
                  pair=summarize(rows, 'pair'), choice=summarize(rows, 'choice'))
    check(report['choice']['at_least_one'] == len(cases)-previous['endpoint']['no_entry']['1']['neither'],
          'immediate comparison count')
    return {'paths.csv': paths, 'results.json': (json.dumps(report, indent=2, sort_keys=True)+'\n').encode()}


def verify(record=False):
    tables = generate()
    for name, body in tables.items():
        if record:
            parents.transmission.a.save(HERE/name, body)
        check((HERE/name).read_bytes() == body, 'output drift '+name)
    return json.loads(tables['results.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true', help='save derived tables if absent')
    print(verify(cli.parse_args().record))
