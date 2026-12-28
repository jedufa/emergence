"""Chronological UID graph and independently reconstructed member paths."""
from bisect import bisect_right
from struct import Struct
from typing import NamedTuple

PARENTS = Struct('<5Q')
EDGES = Struct('<8B')
ENTRY = 57600
FOUNDERS = 256
RANKS = ('min', 'p25', 'p50', 'p75', 'max')


def check(ok, label):
    if not ok:
        raise ValueError(label)


def quartiles(values):
    """Integer nearest ranks, including the lower median of an even cohort."""
    v = sorted(values)
    if not v:
        return dict.fromkeys(RANKS)
    return dict(zip(RANKS, [v[0], *(v[(q*len(v)-1)//4] for q in range(1, 5))], strict=True))


class Counts(NamedTuple):
    transmissions: int = 0
    mutation_enabled: int = 0
    native_targets: int = 0
    native_hits: int = 0
    donor_loci: int = 0
    point_targets: int = 0
    point_changes: int = 0
    additions: int = 0
    deletions: int = 0
    eligible_duplications: int = 0


def edge(pair, side, enabled):
    """One incoming strand before size editing, plus the recorded child width."""
    i = 4*side
    n, m, changes, hits = pair[i:i+4]
    loci = n*(n+9)
    check(n <= 6 and m <= 6 and abs(n-m) <= 1 and changes <= loci and hits <= 128,
          'illegal transmitted strand')
    check(enabled or (n == m and changes == hits == 0), 'mutation under freeze')
    eligible = n > 0 and m == n+1 and pair[5-i] <= n
    return Counts(1, int(enabled), 128*enabled, hits, loci, loci*enabled, changes,
                  int(n < m), int(n > m), int(eligible))


class Graph:
    """World totals count each transmission once. Path counts can share ancestors."""
    def __init__(self, parents, edges, ticks):
        self.parents = parents
        self.edges = edges
        check(len(parents) % PARENTS.size == 0 and
              len(edges) == len(parents)//PARENTS.size*EDGES.size, 'transcript lengths')
        self.short = [0]*(FOUNDERS+1)
        self.long = self.short.copy()
        self.born = self.short.copy()
        self.roots = [0]+[1 << i for i in range(FOUNDERS)]
        self.cache = {branch: {} for branch in ('short', 'long')}
        self.totals = {}
        # Input is chronological. Freeze totals at exactly the sampled ticks.
        totals = [0]*len(Counts._fields)
        records = iter(zip(PARENTS.iter_unpack(parents), EDGES.iter_unpack(edges), strict=True))
        item = next(records, None)
        for t in sorted(set(ticks)):
            while item and item[0][0] <= t:
                (tick, slot, uid, a, b), pair = item
                check(uid == len(self.born) and 0 <= slot < 512 and 0 < a < uid and
                      0 < b < uid and a != b and self.born[-1] <= tick and
                      max(self.born[a], self.born[b]) < tick, 'noncausal parentage')
                self.short.append(1+min(self.short[a], self.short[b]))
                self.long.append(1+max(self.long[a], self.long[b]))
                self.born.append(tick)
                self.roots.append(self.roots[a] | self.roots[b])
                for side in (0, 1):
                    for i, count in enumerate(edge(pair, side, tick <= ENTRY)):
                        totals[i] += count
                item = next(records, None)
            self.totals[t] = Counts(*totals)
        check(item is None, 'birth beyond terminal tick')

    def trace(self, uid, branch):
        """Trace one extremal path, taking the lower parent UID on equal depths."""
        levels = self.short if branch == 'short' else self.long
        memo = self.cache[branch]
        trail = []
        while uid > FOUNDERS and uid not in memo:
            i = uid-FOUNDERS-1
            tick, _, child, a, b = PARENTS.unpack_from(self.parents, i*PARENTS.size)
            check(child == uid, 'misindexed birth')
            # The chosen parent must be one step shallower under this same metric.
            parent = min(p for p in (a, b) if levels[p]+1 == levels[uid])
            pair = EDGES.unpack_from(self.edges, i*EDGES.size)
            trail.append((uid, edge(pair, int(parent == b), tick <= ENTRY)))
            uid = parent
        root, totals = memo[uid] if uid in memo else (uid, Counts())
        for child, step in reversed(trail):
            totals = Counts(*(a+b for a, b in zip(totals, step, strict=True)))
            check(totals.transmissions == levels[child] and
                  self.roots[child] & (1 << (root-1)), 'path depth or root')
            memo[child] = (root, totals)
        return root, totals

    def census(self, seed, sample):
        name, tick, roster, births, eligible, hits, points, growths = sample
        q = self.totals[tick]
        check(births == bisect_right(self.born, tick)-FOUNDERS-1 and
              q.transmissions == 2*births and
              (eligible, hits, points, growths) ==
              (q.eligible_duplications, q.native_hits, q.point_changes, q.additions),
              'world totals')
        check(len(set(x[0] for x in roster)) == len(roster), 'duplicate living UID')
        members = []
        coverage = [0]*FOUNDERS
        ancestry = []
        for uid, short, long in sorted(roster):
            check(0 < uid <= FOUNDERS+births and
                  (self.short[uid], self.long[uid]) == (short, long), 'native depth mismatch')
            roots = self.roots[uid]
            ancestry.append(roots.bit_count())
            while roots:
                bit = roots & -roots
                coverage[bit.bit_length()-1] += 1
                roots ^= bit
            for branch in ('short', 'long'):
                root, counts = self.trace(uid, branch)
                members.append(dict(seed=seed, cohort=name, tick=tick, uid=uid, path=branch,
                                    founder=root, depth=counts.transmissions, born=self.born[uid],
                                    age=tick-self.born[uid], **counts._asdict()))
        world = dict(seed=seed, cohort=name, tick=tick, live=len(roster), births=births,
                     **q._asdict(), founders_represented=sum(n > 0 for n in coverage))
        for key, values in [('short', [x[1] for x in roster]), ('long', [x[2] for x in roster]),
                            ('founders_per_member', ancestry), ('members_per_founder', coverage)]:
            world.update({key+'_'+k: v for k, v in quartiles(values).items()})
        return world, members


def samples(text):
    stream = iter(text.splitlines())
    for line in stream:
        name, *numbers = line.split()
        tick, live, births, eligible, hits, points, growths = map(int, numbers)
        check(0 <= live <= 512 and (live == 0) == (name == 'loss'), 'sample size')
        roster = [tuple(map(int, next(stream).split())) for _ in range(live)]
        yield name, tick, roster, births, eligible, hits, points, growths


def path_totals(members):
    if not members:
        return
    for branch in ('short', 'long'):
        cohort = [m for m in members if m['path'] == branch]
        first = cohort[0]
        row = {k: first[k] for k in ('seed', 'cohort', 'tick', 'path')}
        row.update(live=len(cohort), births=sum(m['depth'] for m in cohort),
                   ticks_to_birth=sum(m['born'] for m in cohort), ages=sum(m['age'] for m in cohort))
        for k in Counts._fields:
            row[k] = sum(m[k] for m in cohort)
        yield row


def summarize(worlds):
    """One vote per world within a sample, including each world's final living cohort."""
    result = {}
    for key in ('founders', 'opening', 'entry', 'last', 'endpoint', 'final_live'):
        labels = ('last', 'endpoint') if key == 'final_live' else (key,)
        cohort = [w for w in worlds if w['cohort'] in labels]
        check(len({w['seed'] for w in cohort}) == len(cohort), 'repeated world')
        stats = {k: quartiles(w[k] for w in cohort)
                 for k in ('tick', 'live', 'short_p50', 'long_p50', 'founders_represented')}
        result[key] = dict(worlds=len(cohort), **stats)
    return result
