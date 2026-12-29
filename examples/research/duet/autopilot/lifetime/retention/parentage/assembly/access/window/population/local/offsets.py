"""Rescore all offsets of the 120-tick historical forecast without changing the rule."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

from . import forecast as f

r, h, check, HERE = f.r, f.h, f.check, f.HERE
WIDTH = 120


@lru_cache(maxsize=1024)
def disks(site):
    """Expand orthogonal neighborhoods to distance four, independently of the direct formula."""
    seen = {site}
    rings = []
    for _ in range(4):
        seen |= set().union(*(r.fam.neighbors(p) for p in seen))
        rings.append(sum(r.SITES[q] for q in seen if q != site))
    return rings


def local_count(a, b, masks, sites):
    if len(sites[a]) > len(sites[b]):
        a, b = b, a
    return sum((disks(p)[3] & masks[b]).bit_count() for p in sites[a])


class Totals:
    def __init__(self):
        self.counter = Counter()
        self.events = set()
        self.distant = set()
        self.maximum = 0

    def add(self, rows):
        self.counter['windows'] += 1
        hits, misses = [], []
        for all_pairs, close, event, d in rows:
            self.counter['cases'] += 1
            self.counter['nearby'] += bool(close)
            if event:
                self.counter['hits'] += 1
                self.events.add(event)
                if not close:
                    self.distant.add(event)
                    self.counter['far_hits'] += 1
                self.maximum = max(d, self.maximum)
                hits.append((all_pairs, close))
            else:
                misses.append((all_pairs, close))
        self.counter['informative'] += bool(hits and misses)
        self.counter['comparisons'] += len(hits)*len(misses)
        for a, near in hits:
            for b, other in misses:
                self.counter['abundance2'] += (a >= b)+(a > b)
                self.counter['near2'] += (near >= other)+(near > other)

    def report(self):
        c = self.counter
        def credit(label):
            return round(c[label]/(2*c['comparisons']), 6) if c['comparisons'] else None
        return dict(windows=c['windows'], informative=c['informative'], cases=c['cases'],
                    nearby=c['nearby'], far=c['cases']-c['nearby'], hits=c['hits'],
                    nearby_hits=c['hits']-c['far_hits'], far_hits=c['far_hits'],
                    events=len(self.events), distant_events=len(self.distant),
                    max_distance=self.maximum or None, comparisons=c['comparisons'],
                    abundance=credit('abundance2'), near=credit('near2'),
                    abundance_double_credit=c['abundance2'], near_double_credit=c['near2'])


def interval_clock(spans):
    """An absence starting at boundary a first qualifies at mating census a+1."""
    open_at, close_at = defaultdict(dict), defaultdict(set)
    for key, series in spans.items():
        if key[0] == key[1] or series[0][0] == h.START:
            continue
        for (_, end), (nxt, _) in zip(series, series[1:]+[(h.STOP+1, None)]):
            if end <= h.STOP:
                open_at[end+1][key] = nxt
                close_at[nxt+1].add(key)
    return open_at, close_at


def run(record, folder):
    meta = r.native.validate(folder)
    original = json.loads((HERE/'forecast.json').read_bytes())
    check(meta == json.loads((HERE/'results.json').read_bytes())['native']
          and original['census'] == meta['records'][r.native.CENSUS], 'mating clock drift')
    spans, _ = h.verify(record, record.types)
    (focus,) = [key for key, cover in spans.items() if any(
        x == 59924 and y == 67610 for (_, x), (y, _) in zip(cover, cover[1:]))]
    open_at, close_at = interval_clock(spans)
    phases = [Totals() for _ in range(WIDTH)]
    overall, gap, phase0 = Totals(), {}, {}
    live = set(record.changes[0][0])
    entry = {record.types[u] for u in live}
    seen = {k: h.START for k in entry}
    for t, _, _, actors in r.native.frames(folder):
        if t+WIDTH-1 > h.STOP:
            continue
        offset = (t-h.START-1) % WIDTH
        additions, removals, size = record.changes[t-h.START]
        live.difference_update(removals)
        check(live == {u for _, u, *_ in actors} and len(live) == len(actors), 'census')
        sites, masks = defaultdict(list), defaultdict(int)
        for _, u, pos, *_ in actors:
            for strand in set(record.pairs[u]):
                sites[strand].append(pos)
                masks[strand] |= r.SITES[pos]
        # Score without information about future births.
        scores = {}
        for key, last in seen.items():
            a, b = key
            if (a != b and key not in entry and last < t-1 and a in sites and b in sites):
                scores[key] = (len(sites[a])*len(sites[b]), local_count(a, b, masks, sites))
        for key in close_at[t]:
            del gap[key]
        gap.update(open_at[t])
        check(scores.keys() == {k for k in gap if all(s in sites for s in k)}, 'eligibility')
        rows, audit = [], []
        for key, (possible, count) in scores.items():
            nxt = gap[key]
            hit = nxt < t+WIDTH
            if hit or not offset:
                full = f.scores(sites[key[0]], sites[key[1]], seen[key])
                check(full[:2] == (possible, count), 'different count at direct check')
                if not offset:
                    audit.append((key == focus, full, nxt))
            rows.append((possible, count, (key, nxt) if hit else None, -full[3] if hit else 0))
        if not offset:
            phase0[t] = audit
        phases[offset].add(rows)
        overall.add(rows)
        live.update(additions)
        check(len(live) == size, 'boundary size')
        for u in live:
            seen[record.types[u]] = t
    check(f.evaluate(phase0, WIDTH) == original['scores'][str(WIDTH)], 'original ranking mismatch')
    values = [phase.report() for phase in phases]
    check(overall.counter['windows'] == h.STOP-h.START-WIDTH+1 and
          sum((p.counter for p in phases), Counter()) == +overall.counter, 'phase completeness')
    return dict(plan=h.w.digest((HERE/'OFFSETS.md').read_bytes()), census=original['census'],
                all_phases=overall.report(), phases_with_far_hits=sum(bool(x['far_hits']) for x in values),
                phases_with_near_lead=sum(x['near_double_credit'] > x['abundance_double_credit']
                                          for x in values), by_offset=values)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'observations', 'spatial'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    evidence = run(h.load(args.work, args.observations), args.spatial)
    raw = (json.dumps(evidence, sort_keys=True, indent=2)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(raw)
    else:
        check(raw == (HERE/'offsets.json').read_bytes(), 'phase evidence drift')
    print(evidence['all_phases'])
