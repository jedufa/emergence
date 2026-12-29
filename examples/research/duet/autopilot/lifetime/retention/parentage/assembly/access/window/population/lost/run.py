"""Aggregate returns in the 15 extinct entrants, with two independent occupancy checks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .. import history as h
from . import native

check, START, HERE = native.check, native.START, native.HERE


def clock(archive, end, exits, transcript):
    """Match births to the frozen donors and close every observed lifetime."""
    pairs = {u: (a, b) for u, a, b in archive['entry']}
    entry = set(pairs)
    check(entry and len(entry) == len(archive['entry']), 'entry or identity')
    births = defaultdict(list)
    parents = native.n.PARENTS
    check(len(transcript) == len(archive['donors'])*parents.size, 'birth count')
    for index, event in enumerate(parents.iter_unpack(transcript)):
        tick, slot, uid, a, b = event
        donors = archive['donors'][index]
        check(uid == archive['first_child']+index and START < tick < end and 0 <= slot < 512
              and a != b and tuple(x//2 for x in donors) == (a, b), 'ordered birth')
        births[tick].append(uid)

    lines = exits.splitlines()
    check(len(lines) == end-START+1, 'elapsed boundaries')
    living, lives, changes = {}, {}, []
    for tick, line in enumerate(lines, START):
        stamp, size, *removed, reused = map(int, line.split())
        arrivals = sorted(entry) if tick == START else births[tick]
        check(stamp == tick and 0 <= reused <= min(len(arrivals), len(removed)),
              'boundary or slot reuse')
        if tick == end:
            check(set(living) == set(archive['last']) and len(living) == len(archive['last']),
                  'last living membership')
        for uid in removed:
            check(uid in living, 'unexpected death')
            lives[uid] = living.pop(uid), tick
        # Both parents predate the newborn and survive this tick. Record
        # actual ordered strands before collapsing to unordered pairs.
        if tick > START:
            for uid in arrivals:
                donors = archive['donors'][uid-archive['first_child']]
                check(uid not in pairs and all(x//2 in living for x in donors), 'impossible parent')
                pairs[uid] = tuple(pairs[x//2][x%2] for x in donors)
        living.update((uid, tick) for uid in arrivals)
        check(len(living) == size and (size == 0) == (tick == end), 'extinction boundary')
        changes.append((arrivals, removed, size))
    check(lives.keys() == pairs.keys(), 'life coverage')
    return pairs, lives, changes


def summarize(episodes, new):
    selected = [spans for spans in episodes.values() if (spans[0][0] > START) == new]
    gaps = [[later[0]-prior[1] for prior, later in zip(spans, spans[1:])] for spans in selected]
    delays = [gap for group in gaps for gap in group]
    check(all(d > 0 for d in delays), 'not a complete absence')
    result = dict(types=len(selected), returning=sum(bool(x) for x in gaps),
                  events=len(delays), max_gap=max(delays, default=0))
    for cutoff in (56, 305):
        result[f'events_{cutoff}'] = sum(g >= cutoff for g in delays)
        result[f'types_{cutoff}'] = sum(any(g >= cutoff for g in group) for group in gaps)
    return result


def world(case, records):
    row, _, archive = case
    ticks = int(row['normal_ticks'])
    pairs, lives, changes = clock(archive, START+ticks, *records)
    check(sum(size for _, _, size in changes) == int(row['normal_decisions']),
          'population clock disagrees with archived decisions')
    types = {u: tuple(sorted(p)) for u, p in pairs.items()}
    codes = {p: h.analysis.signature(*p, archive['gain']) for p in set(types.values())}
    check(archive['gain'] == 96 and all(len(code) == 96 for code in codes.values()), 'motor panel')
    signatures = {u: codes[p] for u, p in types.items()}
    record = h.Record(archive, pairs, lives, changes, types, signatures)
    # The final boundary is empty, so every interval closes before analysis.
    entry, born, last = h.analysis.recount(archive, row, len(archive['last']))[0]
    out = dict(ticks=ticks, entry=entry['members'], births=born['members'],
               deaths=len(lives), last=last['members'])
    for label, tokens, key in [('pairs', types, 'pairs'), ('panel', signatures, 'responses')]:
        episodes, _ = h.verify(record, tokens)
        out[label] = dict(entry=summarize(episodes, False), new=summarize(episodes, True))
        check((out[label]['entry']['types'], out[label]['new']['types']) ==
              (entry[key], born['new_'+key]), 'type census')
    return out


def pooled(rows):
    total = Counter()
    for row in rows:
        total.update({key: value for key, value in row.items() if key != 'max_gap'})
    total['max_gap'] = max(row['max_gap'] for row in rows)
    total['worlds_without_types'] = sum(not r['types'] for r in rows)
    total['worlds_returning'] = sum(bool(r['events']) for r in rows)
    for cutoff in (56, 305):
        total[f'worlds_{cutoff}'] = sum(bool(r[f'events_{cutoff}']) for r in rows)
    return dict(total)


def aggregate(rows):
    check(len(rows) == 15, 'incomplete extinct cohort')
    out = dict(worlds=len(rows), before_entry=1, full_survivor=1,
               challenge_ticks=sum(r['ticks'] for r in rows),
               boundaries=sum(r['ticks']+1 for r in rows),
               shortest=min(r['ticks'] for r in rows), longest=max(r['ticks'] for r in rows))
    for label in ('entry', 'births', 'deaths', 'last'):
        out[label] = sum(r[label] for r in rows)
    check(out['deaths'] == out['entry']+out['births'], 'extinction balance')
    for label in ('pairs', 'panel'):
        out[label] = {k: pooled([r[label][k] for r in rows]) for k in ('entry', 'new')}
    both = sum(bool(r['pairs']['new']['events']) and bool(r['panel']['new']['events'])
               for r in rows)
    pairs, motor = (out[k]['new']['worlds_returning'] for k in ('pairs', 'panel'))
    out['new_overlap'] = dict(both=both, pairs_only=pairs-both, panel_only=motor-both,
                              neither=len(rows)-pairs-motor+both)
    out['predictions'] = dict(pairs=pairs > 0, panel=motor > 0)
    return out


def evaluate(folder):
    cases, records, receipt = native.read(folder)
    result = aggregate([world(case, raw) for case, raw in zip(cases, records, strict=True)])
    result.update(plan_sha256=native.digest(native.PLAN.read_bytes()), evidence_sha256=receipt,
                  archive_sha256=native.digest((native.source.DATA/'results.json').read_bytes()))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='verified private replay receipts')
    args = cli.parse_args()
    result = evaluate(args.work)
    check(result == json.loads((HERE/'results.json').read_bytes()), 'aggregate drift')
    print(result['worlds'], 'extinct worlds verified. New returns by world', result['new_overlap'])
