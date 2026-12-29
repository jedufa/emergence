"""Detached audit of colony endpoint lineages. This does not simulate selection."""
import argparse
import csv
from collections import deque
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEGAL = (0, 1, 3, 7, 6, 4)
SEEN = ((-1, False), (-1, True), (1, False), (1, True), (0, False))
MASK = 2**64-1


def require(test, why):
    if not test:
        raise ValueError(why)


def uniform64(seed):
    """Standard mt19937_64 initialization and output, for the founder draw only."""
    a = [seed]
    for i in range(1,312):
        x = a[-1]
        a.append((6364136223846793005*(x ^ (x >> 62)) + i) & MASK)
    while True:
        for i in range(312):
            x = (a[i] & ~0x7fffffff) | (a[(i+1)%312] & 0x7fffffff)
            a[i] = a[(i+156)%312] ^ (x >> 1) ^ (0xb5026f5aa96619e9 if x & 1 else 0)
            y = a[i]
            y ^= (y >> 29) & 0x5555555555555555
            y ^= (y << 17) & 0x71d67fffeda60000
            y ^= (y << 37) & 0xfff7eee000000000
            yield y ^ (y >> 43)


def founders(pool):
    require(type(pool) is int and 0 <= pool <= MASK - 98255150000, 'bad pool')
    rng = uniform64(98255150000+pool)
    def pick(n):
        while True:
            x = next(rng)
            if x >= 2**64 % n:
                return x % n
    return [LEGAL[pick(6)] + 8*LEGAL[pick(6)] + 64*pick(4096) for _ in range(256)]


def legal(g):
    return 0 <= g < 2**18 and g%8 in LEGAL and (g//8)%8 in LEGAL


def read(g, state, cue):
    return g >> (3*state+1+cue) & 1


def update(g, state, cue, rose):
    return g >> (8+6*state+2*cue+int(rose)) & 1


def hits(g):
    """Queries after externally imposed outcomes, even if the table would rest."""
    points = 0
    for start, first_won in product((-1,1), (False,True)):
        state = update(g, 0, start, first_won)
        state = update(g, state, -start, not first_won)
        winner = start if first_won else -start
        for blank in range(1,6):
            state = update(g, state, 0, False)
            if blank in (2,5):
                points += read(g, state, winner) + 1-read(g, state, -winner)
    return points


def step(g, state, cue, good):
    """The cell receives a gain only if it gathered on a paying cue."""
    chosen = read(g, state, cue)
    return chosen, update(g, state, cue, good and chosen)


def _agree(g, initial, other):
    """Check all reachable pairs, including repeated costly blanks, from birth."""
    pending = deque([(0,initial)])
    seen = set()
    while pending:
        pair = pending.popleft()
        if pair in seen:
            continue
        seen.add(pair)
        for cue, good in SEEN:
            a, x = step(g, pair[0], cue, good)
            b, y = other(pair[1], cue, good)
            if a != b:
                return False
            pending.append((x,y))
    return True


def equivalent(g, h):
    """Equal actions on all finite offer histories, without energy truncation."""
    require(legal(g) and legal(h), 'invalid table')
    return _agree(g, 0, lambda state, cue, good: step(h, state, cue, good))


def persistent(target, cue, good):
    take = cue == target
    return take, -target if take and not good else target


def preference(g):
    """Initial scent for either exact persistent strategy. Zero means no match."""
    if g == -1:
        return 0
    require(legal(g), 'invalid table')
    matches = [t for t in (-1,1) if _agree(g, t, persistent)]
    require(len(matches) <= 1, 'ambiguous preference')
    return matches[0] if matches else 0


def graft(g, source, mask):
    out = (g & ~mask) | (source & mask)
    if not legal(out):
        return 'illegal'
    if g == out:
        return 'already'
    return 'pass' if hits(out) == 16 else 'fail'


def crossing(row):
    """Recover the recorded first nonpassing -> passing edge, independently rescore it."""
    old, new = row['prior'], row['acquired']
    bit = old ^ new
    require(legal(old) and legal(new) and bit.bit_count()==1, 'invalid transition')
    require(hits(old)<16 and hits(new)==16 and new ^ bit == old, 'failed reversion')
    endpoint = row['draw']
    founder = row['founder']
    reverted = (endpoint & ~bit) | (old & bit)
    transplanted = (founder & ~bit) | (new & bit)
    return dict(bit=bit.bit_length()-1, allele=int(bool(new & bit)), prior_hits=hits(old),
                affects_behavior=not equivalent(old,new), founder_graft=graft(row['founder'],new,bit),
                endpoint_revert=graft(row['draw'],old,bit), acquired_rule=preference(new),
                retained_behavior=equivalent(new,endpoint),
                founder_graft_rule=preference(transplanted) if legal(transplanted) else None,
                reverted_rule=preference(reverted) if legal(reverted) else None)


def grouping(records):
    classes = []
    for r in records:
        for group in classes:
            if equivalent(r['draw'],group['representative']):
                group['ids'].append(r['id'])
                break
        else:
            classes.append(dict(representative=r['draw'], ids=[r['id']]))
    return classes


def audit(file):
    with file.open() as fp:
        rows = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(fp)]
    require([(r['id'],r['gap'],r['mutate']) for r in rows] ==
            list(product(range(128),range(2),range(2))), 'pool order')
    result = []
    matches = {str(a)+str(b):[] for a,b in product(range(2),repeat=2)}
    initially = {}
    for i in range(128):
        pool = founders(i)
        block = rows[4*i:4*i+4]
        count = sum(bool(preference(g)) for g in pool)
        if count:
            initially[str(i)] = count
        require({sum(hits(g)==16 for g in pool)} == {r['initial'] for r in block}, 'founder count')
        for r in block:
            require((r['live']==0) == (r['draw']==-1), 'extinction mismatch')
            if r['live']:
                if preference(r['draw']):
                    matches[str(r['gap'])+str(r['mutate'])].append(i)
                require(r['founder'] in pool and legal(r['draw']), 'missing founder or bad endpoint')
                require((r['first_generation']==0) == (hits(r['founder'])==16), 'founder score')
                require((r['first_generation']>0) == (r['prior']>=0 and r['acquired']>=0),
                        'recorded edge')
                if r['first_generation']>0:
                    crossing(r)
        r = block[-1]
        if not r['live']:
            continue
        g = r['draw']
        entry = {k:r[k] for k in ('id','draw','first_generation','initial','reversions')}
        entry.update(hits=hits(g), preference=preference(g),
                     genotype_in_pool=pool.count(g),
                     behavior_in_pool=sum(equivalent(g,f) for f in pool),
                     rules_in_pool=count)
        if r['first_generation']>0:
            entry['edge'] = crossing(r)
        result.append(entry)
    passed = [r for r in result if r['hits']==16]
    return dict(pools_sha256=sha256(file.read_bytes()).hexdigest(), occupied=len(result),
                passing=len(passed), genotypes=len({r['draw'] for r in passed}),
                classes=grouping(passed), draws=result, initial_matches=initially,
                policy_ids_by_gap_mutation=matches)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args = cli.parse_args()
    result = audit(HERE/'pools.csv')
    file = HERE/'lineage.json'
    if args.record:
        with file.open('x') as out:
            out.write(json.dumps(result,indent=2,sort_keys=True)+'\n')
    require(json.loads(file.read_bytes())==result,'lineage results drift')
    print(result['occupied'],result['passing'],result['genotypes'],len(result['classes']))
