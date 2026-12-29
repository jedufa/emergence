"""Location ranking with exact carrier counts and one vote per distinct return."""
import argparse
from collections import Counter, defaultdict, namedtuple
from fractions import Fraction
import json
from pathlib import Path

from . import offsets as o
from ..lost.spatial import run as lost

h, r, check, HERE = o.h, o.r, o.check, o.HERE
Row = namedtuple('Row', 'event key counts near last')
LABELS = ('matched', 'shared', 'last', 'original')


class Study:
    def __init__(self):
        self.by_event = {k: defaultdict(Counter) for k in LABELS}
        self.all = Counter()
        self.events = set()
        self.original_events = set()

    def add(self, rows, original):
        misses = [q for q in rows if q.event is None]
        for x in rows:
            if x.event is None:
                continue
            self.events.add(x.event)
            if original:
                self.original_events.add(x.event)
            for y in misses:
                answer = (x.near > y.near)-(x.near < y.near)
                self.all[answer] += 1
                if x.counts != y.counts:
                    continue
                self.by_event['matched'][x.event][answer] += 1
                if set(x.key) & set(y.key):
                    self.by_event['shared'][x.event][answer] += 1
                if x.last == y.last:
                    self.by_event['last'][x.event][answer] += 1
                if original:
                    self.by_event['original'][x.event][answer] += 1

    def report(self, label):
        rows = self.by_event[label]
        credits = [Fraction(2*c[1]+c[0], 2*sum(c.values())) for c in rows.values()]
        total = self.original_events if label == 'original' else self.events
        n = len(credits)
        counts = sum(rows.values(), Counter())
        size = sum(counts.values())
        mean = sum(credits, Fraction())/n if n else None
        return dict(events=len(total), supported=n, unsupported=len(total)-n,
                    histories=len({e[0] for e in rows}),
                    above=sum(x > Fraction(1,2) for x in credits),
                    below=sum(x < Fraction(1,2) for x in credits),
                    equal=sum(x == Fraction(1,2) for x in credits),
                    mean=round(float(mean), 6) if n else None,
                    positive=mean > Fraction(1,2) if n else None,
                    pooled=round((2*counts[1]+counts[0])/(2*size), 6) if size else None,
                    wins=counts[1], losses=counts[-1], ties=counts[0], comparisons=size)

    def verify(self, expected, comparisons, doubled):
        check((len(self.events), sum(self.all.values()), 2*self.all[1]+self.all[0]) ==
              (expected, comparisons, doubled), 'different unrestricted comparisons')
        return {k:self.report(k) for k in LABELS}


def analyze(study, world, record, frames):
    spans, _ = h.verify(record, record.types)
    opens, closes = o.interval_clock(spans)
    active = {}
    last = {key: h.START for key in spans if spans[key][0][0] == h.START}
    end = h.START+len(record.changes)-1
    living = set(record.changes[0][0])
    for tick, actors in frames:
        if tick+o.WIDTH-1 > end:
            continue
        additions, removals, size = record.changes[tick-h.START]
        living.difference_update(removals)
        check({x[1] for x in actors} == living and len(actors) == len(living), 'census')
        sites, masks = defaultdict(list), defaultdict(int)
        for _, uid, pos, *_ in actors:
            for strand in set(record.pairs[uid]):
                sites[strand].append(pos)
                masks[strand] |= r.SITES[pos]
        for key in closes[tick]:
            del active[key]
        active.update(opens[tick])
        rows = []
        for key, back in active.items():
            a, b = key
            if a not in sites or b not in sites:
                continue
            check(not masks[a] & masks[b] and last[key] < tick-1, 'eligible absence')
            counts = tuple(sorted((len(sites[a]), len(sites[b]))))
            near = o.local_count(a, b, masks, sites)
            event = (world, key, back) if back < tick+o.WIDTH else None
            rows.append(Row(event, key, counts, near, last[key]))
        study.add(rows, (tick-1-h.START) % o.WIDTH == 0)
        living.update(additions)
        check(len(living) == size, 'completed boundary')
        for uid in living:
            last[record.types[uid]] = tick


def compute(record, spatial, losses, other):
    receipt = json.loads((HERE/'offsets.json').read_bytes())['all_phases']
    full = Study()
    analyze(full, 0, record, ((t, rows) for t, _, _, rows in r.native.frames(spatial)))
    main = full.verify(receipt['events'], receipt['comparisons'], receipt['near_double_credit'])
    reference = json.loads((lost.native.HERE/'results.json').read_bytes())
    cases, identity = lost.native.read(losses, other)
    cases = list(cases)
    check(identity == reference['evidence_sha256'] and len(cases) == 15, 'loss cohort')
    held = Study()
    for index, (case, raw, path) in enumerate(cases, 1):
        row, _, archive = case
        end = h.START+int(row['normal_ticks'])
        pairs, lives, changes = lost.losses.clock(archive, end, *raw)
        types = {u: tuple(sorted(p)) for u, p in pairs.items()}
        record = h.Record(archive, pairs, lives, changes, types, {})
        with path.open('rb') as stream:
            frames = ((t, rows) for t, _, rows in lost.native.frames(stream, end))
            analyze(held, index, record, frames)
    prior = reference['phases']['all']
    credit = prior['scores']['near']
    rest = held.verify(prior['returns_hit'], prior['comparisons'], 2*credit['wins']+credit['ties'])
    return dict(plan=h.w.digest((HERE/'MATCH.md').read_bytes()), survivor=main, losses=rest)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'observations', 'spatial', 'losses', 'other'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    evidence = compute(h.load(args.work, args.observations), args.spatial, args.losses, args.other)
    raw = (json.dumps(evidence, sort_keys=True, indent=2)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(raw)
    else:
        check(raw == (HERE/'matched.json').read_bytes(), 'matched result drift')
    print(evidence['survivor']['matched'], evidence['losses']['matched'])
