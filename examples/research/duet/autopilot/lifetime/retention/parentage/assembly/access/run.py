"""Enumerate the ways recorded parental contacts could supply a delayed response."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path

from .. import run as a

HERE = Path(__file__).resolve().parent
check = a.check
BOUNDARIES = tuple(i*(i+9)+1 for i in range(7))
SLOTS = ('ordinary', 'rows')


def strands(parent, rule):
    """Count masks, retaining duplicate strings and each labelled base choice."""
    check(len(parent) == 2 and rule in SLOTS, 'bad parent or rule')
    common = min(BOUNDARIES.index(len(x)) for x in parent)
    for x in parent:
        check(x.startswith('s') and set(x[1:]) <= set('0123456'), 'bad sequence')
    if rule == 'ordinary':
        return Counter(parent)
    out = Counter()
    for side in range(2):
        for bits in product((0, 1), repeat=max(0, common-1)):
            token = list(parent[side])
            for i, value in enumerate(bits, 1):
                if value:
                    lo, hi = BOUNDARIES[i:i+2]
                    token[lo:hi] = parent[1-side][lo:hi]
            out[''.join(token)] += 1
    check(out.total() == 2**max(1, common), 'wrong mask count')
    return out


def dense(pair, tape):
    """Run only for hits. Use the independent dense decoder and recurrence."""
    genes, starts = a.r.source.model(pair)
    e = a.r.source.e
    for changed in (False, True):
        h = [0]*len(starts)
        for k, (choice, energy, base) in enumerate(tape, 1):
            score = list(base)
            for i, x in zip(starts, h, strict=True):
                for j, weight in enumerate(genes[i+2:i+9]):
                    score[j] += e.sign(x)*96*weight
            target = 5 if k == 305 and changed else choice
            check(max(range(7), key=score.__getitem__) == target, 'dense winner')
            if k == 305:
                check(score.count(max(score)) == 1, 'non-strict terminal choice')
            else:
                h = e.next_hidden(genes, h, 78 if k == 9 and changed else energy)


class Experiment:
    def __init__(self, focal):
        self.target = a.canonical(focal)
        self.passing = set()
        self.cases = {}
        self.cached = lru_cache(maxsize=400000)(self.evaluate)

    def evaluate(self, canonical):
        code = a.outcome(canonical)[0]
        if not code and canonical not in self.passing:
            dense(canonical, a.tape())
            self.passing.add(canonical)
        return code

    def contact(self, parents, rule):
        left, right = sorted(a.canonical(x) for x in parents)
        key = left, right, rule
        if key not in self.cases:
            p, q = (strands(x, rule) for x in (left, right))
            hits = Counter()
            for x, y in product(p, q):
                pair = a.canonical((x, y))
                if not self.cached(pair):
                    hits[pair] += p[x]*q[y]
            self.cases[key] = (hits, p.total()*q.total())
        return self.cases[key]


def at_entry(exp, entries):
    total = reachable = ways = 0
    hits, participants = set(), set()
    exact, exact_ways = 0, 0
    for i, j in combinations(range(len(entries)), 2):
        parents = entries[i], entries[j]
        target = 0
        # Do not keep a large cache of encounters seen only once.
        n = 0
        for pair in product(*parents):
            k = a.canonical(pair)
            total += 1
            if exp.cached(k) == 0:
                hits.add(k)
                target += int(k == exp.target)
                n += 1
        if n:
            participants.update((i, j))
        exact += target > 0
        exact_ways += target
        reachable += n > 0
        ways += n
    check(total == 4*(len(entries)*(len(entries)-1)//2), 'entry label count')
    exp.entrants = hits
    return dict(participants=len(participants), exact_pairs=exact, exact_masks=exact_ways,
                pairs=total//4, masks=total, accessible=reachable,
                successful_masks=ways, different_pairs=len(hits-{exp.target}),
                focal_accessible=exp.target in hits)


def rational(value):
    return [value.numerator, value.denominator]


def summarize(records, rule, target, focus_tick):
    events = [(u, t, parents, trials[rule]) for u, t, parents, trials in records]
    passing = [(u, t, parents, hits, den) for u, t, parents, (hits, den) in events if hits]
    check(passing, 'no hit in factual opportunities')
    earliest, tick = passing[0][:2]
    distinct = {k for _, _, _, hits, _ in passing for k in hits}
    mass = sum(Fraction(hits.total(), d) for _, _, _, hits, d in passing)
    focal = sum(Fraction(hits[target], d) for _, _, _, hits, d in passing)
    check(Fraction(0) <= focal <= mass <= len(passing), 'probability accounting')
    return dict(contacts=len(events), distinct_parent_ids=len({p for _, _, p, _ in events}),
                total_masks=sum(d for _, _, _, (_, d) in events),
                successful_masks=sum(hits.total() for _, _, _, hits, _ in passing),
                accessible=len(passing), unique_parents=len({p for _, _, p, _, _ in passing}),
                first_child=earliest, first_tick=tick, births_at_first_tick=sum(t == tick for _, t, *_ in events),
                at_first_tick=sum(t == tick for _, t, *_ in passing),
                before_focal=sum(u < a.UID for u, *_ in passing),
                earlier_ticks=sum(t < focus_tick for _, t, *_ in passing),
                at_focal_tick=sum(t == focus_tick for _, t, *_ in passing),
                before_focal_tick_count=len({t for _, t, *_ in passing if t < focus_tick}),
                distinct_passing=len(distinct), different_passing=len(distinct-{target}),
                accessible_exact=sum(target in hits for _, _, _, hits, _ in passing),
                accessible_other=sum(bool(hits.keys()-{target}) for _, _, _, hits, _ in passing),
                mass=rational(mass), exact_mass=rational(focal), other_mass=rational(mass-focal))


def run(work, groups=None):
    data, forms = a.report(work)
    check(a.aggregate(data) == json.loads((a.HERE/'summary.json').read_bytes()), 'assembly drift')
    archive = json.loads(a.n.m.first.native.old.SOURCE.read_bytes())
    first = archive['first_child']
    exp = Experiment(forms[a.UID].pair)
    for u, _, _ in archive['entry']:
        f = forms[u]
        check(exp.cached(a.canonical(f.pair)) == f.code != 0, 'entry code drift')
    entries = [forms[u].pair for u, _, _ in archive['entry']]
    entry = at_entry(exp, entries)
    contacts, winners, extra, labels = [], [], [], set()
    for u in range(first, len(forms)+1):
        f = forms[u]
        pair = a.canonical(f.pair)
        check(exp.cached(pair) == f.code, 'frozen child mismatch')
        ids = tuple(sorted(d//2 for d in f.donors))
        check(ids[0] != ids[1], 'self-contact')
        parents = tuple(forms[x].pair for x in ids)
        labels.add(tuple(sorted(map(a.canonical, parents))))
        trials = {key: exp.contact(parents, key) for key in SLOTS}
        ordinary, rows = (trials[key][0] for key in SLOTS)
        check(ordinary.keys() <= rows.keys(), 'exchange lost an intact possibility')
        contacts.append((u, f.tick, ids, trials))
        if f.code == 0:
            check(pair == exp.target and pair in ordinary, 'missing actual pair')
            winners.append(dict(child=u, tick=f.tick, **{
                key: dict(total=d, match=hits.total(), exact=hits[pair])
                for key, (hits, d) in trials.items()}))
        if rows and not ordinary:
            extra.append((u, f.tick))
    check(len(entries) == 512 and len(winners) == 6 and len(contacts) == 43746 and
          [r['child'] for r in winners] == [x['uid'] for x in data['hits'] if x['uid'] >= first],
          'coverage')
    metrics = {k: summarize(contacts, k, exp.target, forms[a.UID].tick) for k in SLOTS}
    check(metrics['rows']['accessible']-metrics['ordinary']['accessible'] == len(extra),
          'new opportunity count')
    new_mass, prior_mass = Fraction(), Fraction()
    distinct = {k: set() for k in SLOTS}
    passing = {k: set() for k in SLOTS}
    novel = set()
    for u, _, ids, trials in contacts:
        parents = tuple(sorted(a.canonical(forms[x].pair) for x in ids))
        for law, (hits, _) in trials.items():
            if hits:
                passing[law].add(parents)
                distinct[law].update(hits)
        hits, d = trials['rows']
        if trials['ordinary'][0]:
            prior_mass += Fraction(hits.total(), d)
        else:
            novel.update(hits)
            new_mass += Fraction(hits.total(), d)
    for k in SLOTS:
        metrics[k]['distinct_parent_controllers_passing'] = len(passing[k])
    check(rational(new_mass + prior_mass) == metrics['rows']['mass'], 'mass split')
    if groups is not None:
        groups.update(distinct, entry=exp.entrants, new=novel, focal={exp.target})
    return dict(new_mass=rational(new_mass), old_contact_mass=rational(prior_mass),
                entry=entry, encounters=metrics, distinct_parent_controllers=len(labels),
                recorded=winners, newly_accessible=len(extra),
                new_first=list(extra[0]) if extra else None,
                assembly_sha256=data['sha256'], plan_sha256=a.sha256((HERE/'PLAN.md').read_bytes()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = run(args.work.resolve())
    path = HERE/'results.json'
    payload = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with path.open('xb') as f:
            f.write(payload)
    check(payload == path.read_bytes(), 'different access report')
    print('All fixed encounter counts agree.')
