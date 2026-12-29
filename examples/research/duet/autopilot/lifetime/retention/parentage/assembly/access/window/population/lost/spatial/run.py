"""Measure the 120-tick ranking across all phases in each archived loss."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path

from .. import run as losses
from ...local import forecast as f
from . import native

check, START, WIDTH = native.check, native.census.START, 120
RULE = ('abundance', 'near')
MODES = ('original', 'shifted', 'all')


def series(record, parents, stream):
    """Make each snapshot before admitting births on that tick."""
    end = START + len(record.changes) - 1
    live = set(record.changes[0][0])
    entry = {record.types[u] for u in live}
    last = dict.fromkeys(entry, START)
    next_id = record.archive['first_child']
    windows, actors = [], 0
    for tick, first, rows in native.frames(stream, end):
        added, dead, size = record.changes[tick-START]
        live.difference_update(dead)
        people = {a[1]: f.r.fam.Resident(*a) for a in rows}
        check(people.keys() == live and len(people) == len(rows) and first == next_id,
              'census clock or membership')
        actors += len(rows)
        if tick + WIDTH - 1 <= end:
            scores = f.snapshot(record.pairs, rows, entry, last, tick)
            strands = {x for uid in live for x in record.pairs[uid]}
            windows.append((tick, scores, strands))
        wishes, _, births, _ = f.r.fam.settle(people, first)
        check(all(p.partner == wishes[p.uid] for p in people.values()), 'native wishes')
        check(sorted(x[1:] for x in births) == sorted(parents.get(tick, ())) and
              sorted(x[2] for x in births) == sorted(added), 'native children or parents')
        live.update(added)
        next_id += len(added)
        check(len(live) == size, 'completed boundary count')
        for uid in live:
            last[record.types[uid]] = tick
    check(not live and len(windows) == max(0, end-START-WIDTH+1), 'forecast coverage')
    return windows, actors


def outcomes(index, record, windows, spans):
    """Check all eligible sets against whole-life intervals, then attach outcomes."""
    candidates = {key: intervals for key, intervals in spans.items()
                  if intervals[0][0] > START and key[0] != key[1]}
    births = defaultdict(list)
    for tick, (added, _, _) in enumerate(record.changes[1:], START+1):
        for uid in added:
            births[record.types[uid]].append(tick)
    for tick, table, strands in windows:
        eligible = {key for key, occ in candidates.items() if occ[0][0] < tick
                    and key[0] in strands and key[1] in strands and
                    not any(lo <= tick-1 < hi for lo, hi in occ)}
        check(eligible == table.keys(), 'risk set mismatch')
        cases = []
        for key, score in table.items():
            cover = candidates[key]
            check(max(hi-1 for _, hi in cover if hi < tick) == score[-1], 'last sighting')
            birth = births[key]
            pos = bisect_left(birth, tick)
            future = birth[pos] if pos < len(birth) else None
            check(future == next((lo for lo, _ in cover if lo >= tick), None), 'return clock')
            hit = future is not None and future < tick + WIDTH
            cases.append((score, (index, key, future) if hit else None))
        yield tick, cases


def returns(index, end, spans):
    """Reconcile the previous return census with the all-phase opportunity set."""
    events = set()
    identical = late = 0
    for key, cover in spans.items():
        if cover[0][0] <= START:
            continue
        for (_, gone), (back, _) in zip(cover, cover[1:]):
            # Earliest eligible start is gone+1. Both components must persist
            # until a return because this challenge copies only intact strands.
            if key[0] == key[1]:
                identical += 1
            elif gone + WIDTH > end:
                late += 1
            else:
                events.add((index, key, back))
    return events, identical, late


def world(index, case, records, path):
    row, _, archive = case
    ticks = int(row['normal_ticks'])
    pairs, lives, changes = losses.clock(archive, START+ticks, *records)
    types = {u: tuple(sorted(p)) for u, p in pairs.items()}
    record = f.h.Record(archive, pairs, lives, changes, types, {})
    with path.open('rb') as stream:
        windows, actors = series(record, native.census._parents(records[1]), stream)
    check(actors == int(row['normal_decisions'])-len(lives), 'post-death actor count')
    spans, _ = f.h.verify(record, types)
    tagged = list(outcomes(index, record, windows, spans))
    events, identical, late = returns(index, START+ticks, spans)
    check(events == {e for _, cases in tagged for _, e in cases if e is not None},
          'incomplete event coverage')
    return ticks, actors, tagged, identical, late


def summarize(windows):
    """Rank solely within one history at one time, then pool credits."""
    rows, hits, distant = [], set(), set()
    largest = None
    for tick, cases in windows:
        rows.append([(score, event is not None) for score, event in cases])
        for score, event in cases:
            if event is not None:
                hits.add(event)
                if not score[1]:
                    distant.add(event)
                largest = max(largest or 0, -score[3])
    raw = f.summarize(rows)
    scores = {key: raw['scores'][key] for key in RULE}
    baseline, near = (scores[k] for k in RULE)
    gain2 = 2*(near['wins'] - baseline['wins']) + near['ties'] - baseline['ties']
    total = raw['comparisons']
    check(raw['near_gain'] == (round(gain2/(2*total), 6) if total else None), 'gain check')
    return dict(windows=len(rows), informative=raw['informative'], comparisons=total,
                nearby=raw['nearby'], farther=raw['farther'], returns_hit=len(hits),
                distant_returns_hit=len(distant), max_hit_distance=largest, scores=scores,
                near_gain=raw['near_gain'], gain_twice=gain2)


def select(windows, mode):
    if mode == 'all':
        return windows
    check(mode in ('original', 'shifted'), 'unknown phase group')
    return [(t, rows) for t, rows in windows if ((t-START-1) % WIDTH == 0) == (mode == 'original')]


def support(windows):
    data = summarize(windows)
    del data['scores']
    return data


def evaluate(work, spatial):
    cases, receipt = native.read(work, spatial)
    observations = []
    histories = []
    identical = late = 0
    for index, (case, records, path) in enumerate(cases, 1):
        ticks, actors, windows, same, short = world(index, case, records, path)
        identical += same
        late += short
        groups = {mode: support(select(windows, mode)) for mode in MODES}
        histories.append(dict(ticks=ticks, actors=actors, **groups))
        observations.extend(windows)
    check(len(histories) == 15, 'incomplete loss cohort')
    stats = {mode: summarize(select(observations, mode)) for mode in MODES}
    original, shifted, full = stats['original'], stats['shifted'], stats['all']
    for key in ('windows', 'informative', 'comparisons', 'gain_twice'):
        check(full[key] == original[key]+shifted[key], 'nonadditive phase scores')
    for group in ('nearby', 'farther'):
        for field in ('cases', 'hits'):
            check(full[group][field] == original[group][field]+shifted[group][field],
                  'phase coverage')
    for mode in MODES:
        for key in ('windows', 'informative', 'comparisons', 'gain_twice',
                    'returns_hit', 'distant_returns_hit'):
            check(sum(one[mode][key] for one in histories) == stats[mode][key],
                  'cross-population comparison')
    passes = full['gain_twice'] > 0 if full['comparisons'] else None
    coverage = dict(identical=identical, distinct_too_late=late, distinct_hit=full['returns_hit'])
    prior = json.loads((losses.HERE/'results.json').read_bytes())['pairs']['new']['events']
    check(sum(coverage.values()) == prior, 'loss cohort return drift')
    return dict(plan_sha256=native.digest(native.PLAN.read_bytes()), evidence_sha256=receipt,
                support=histories, phases=stats, prediction=passes, coverage=coverage,
                frames=sum(row['ticks'] for row in histories),
                actors=sum(row['actors'] for row in histories))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='verified loss records')
    cli.add_argument('--spatial', type=Path, required=True, help='verified mating records')
    args = cli.parse_args()
    output = evaluate(args.work, args.spatial)
    check(output == json.loads((native.HERE/'results.json').read_bytes()), 'forecast drift')
    print(output['phases']['all']['comparisons'], 'comparisons, pooled gain',
          output['phases']['all']['near_gain'])
