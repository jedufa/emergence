"""Reappearances of controller pairs and short-panel responses after empty boundaries."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .. import recovery
from . import history as h

HERE = Path(__file__).resolve().parent
check, w = h.check, h.w


def report(episodes, new):
    selected = [spans for spans in episodes.values() if (spans[0][0] > h.START) == new]
    def lengths(spans):
        return [s1-t0 for (_, t0), (s1, _) in zip(spans, spans[1:])]
    delays = [g for spans in selected for g in lengths(spans)]
    check(not delays or min(delays) > 0, 'incorrect absence')
    return dict(types=len(selected), no_return=sum(len(x) == 1 for x in selected),
                once=sum(len(x) == 2 for x in selected), several=sum(len(x) > 2 for x in selected),
                returning=sum(len(x) > 1 for x in selected), events=len(delays),
                max_gap=max(delays, default=0), max_returns=max(map(len, selected), default=0)-1,
                gaps_56=sum(g >= 56 for g in delays), gaps_305=sum(g >= 305 for g in delays),
                types_gap_56=sum(any(g >= 56 for g in lengths(x)) for x in selected),
                types_gap_305=sum(any(g >= 305 for g in lengths(x)) for x in selected),
                endpoint=sum(x[-1][1] == h.STOP+1 for x in selected),
                returned_at_end=sum(len(x) > 1 and x[-1][1] == h.STOP+1 for x in selected),
                first_return_to_end=sum(len(x) == 2 and x[-1][1] == h.STOP+1 for x in selected))


def classify(previous, entrants):
    check(previous and entrants, 'not a return')
    if previous.isdisjoint(entrants):
        return 'all_new'
    return 'all_seen' if entrants <= previous else 'mixed'


def recurrence(record, spans, members):
    out = {'entry': Counter(), 'new': Counter()}
    for key, times in spans.items():
        dest = out['new' if times[0][0] > h.START else 'entry']
        for t, _ in times[1:]:
            old = {record.types[u] for u in members[key] if record.intervals[u][0] < t}
            born = {record.types[u] for u in members[key] if record.intervals[u][0] == t}
            label = classify(old, born)
            dest[label] += 1
            dest['distinct_pairs_across_events'] += len(born)
            dest['never_seen_at_return'] += len(born-old)
    return out


def ancestral_return(record, spans, members):
    """Count initial returns of new pairs, separately for identical strands."""
    entries = record.archive['first_child']
    start = {u: x for u, (x, _) in record.intervals.items()}
    end = {u: y for u, (_, y) in record.intervals.items()}
    stats = {'equal': Counter(), 'different': Counter()}
    for key, times in spans.items():
        if len(times) == 1 or times[0][0] == h.START:
            continue
        result = stats['equal' if key[0] == key[1] else 'different']
        result['types'] += 1
        lo, hi = times[0][1], times[1][0]
        old = {u for u in members[key] if start[u] < lo}
        born = {u for u in members[key] if start[u] == hi}
        check(old and born and all(u >= entries for u in old | born), 'entry member or empty')
        categories, schedules = set(), []
        for u in sorted(born):
            result['births'] += 1
            paths = [recovery.ancestry(2*u+i, record.archive) for i in (0, 1)]
            earlier = [{s//2 for s in path[1:]} & old for path in paths]
            code = ('both_same' if earlier[0] & earlier[1] else 'both_different'
                    if all(earlier) else 'one' if any(earlier) else 'neither')
            result['birth_'+code] += 1
            categories.add(code)
            separate = True
            for tick in range(lo, hi):
                a, b = [recovery.holder(path, tick, start, end) for path in paths]
                check(tuple(record.pairs[s//2][s%2] for s in (a, b)) == record.pairs[u],
                      'changed physical sequence')
                separate &= a//2 != b//2
            check(separate or key[0] == key[1], 'different strands on a single carrier')
            schedules.append(separate)
            result['birth_paths_always_separate'] += int(separate)
        result['type_'+(categories.pop() if len(categories) == 1 else 'mixed')] += 1
        result['type_at_least_one_separated'] += any(schedules)
    return stats


def evaluate(record):
    exact, by_pair = h.verify(record, record.types)
    motor, by_motor = h.verify(record, record.signatures)
    focal = exact[record.types[w.a.UID]]
    check(focal == [(58550, 59308), (59364, 59370)], 'previous return timing')
    result = {k: {'entry': report(rows, False), 'new': report(rows, True)}
              for k, rows in (('pairs', exact), ('panel', motor))}
    result['response_sources'] = recurrence(record, motor, by_motor)
    result['ancestry'] = ancestral_return(record, exact, by_pair)
    for k in ('entry', 'new'):
        counts = result['response_sources'][k]
        check(sum(counts[x] for x in ('all_new', 'all_seen', 'mixed')) == result['panel'][k]['events'],
              'return coverage')
    check(sum(v['types'] for v in result['ancestry'].values()) ==
          result['pairs']['new']['returning'], 'missing ancestry')
    result.update(boundaries=len(record.changes), births=len(record.archive['donors']),
                  source_sha256=w.digest((w.HERE/'results.json').read_bytes()),
                  plan_sha256=w.digest((HERE/'PLAN.md').read_bytes()))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    file = HERE/'results.json'
    result = evaluate(h.load(args.work, args.observations))
    raw = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with file.open('xb') as f:
            f.write(raw)
    check(raw == file.read_bytes(), 'different population windows')
    print('Checked all response and sequence intervals')
