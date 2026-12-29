"""Reconstructed versus inherited responses in a frozen digital pedigree."""
from collections import Counter
import itertools
from functools import lru_cache
import json
from . import run as f

check, r = f.check, f.r
UID = 216457
EDIT, TARGET = f.mechanism.CASES[UID]
NAME = ('child', 'left', 'right', 'other')


def recombine(recurrence, readout):
    """Align widths, neutralizing rows absent in either block."""
    zero = (0, [], [0]*7)
    return [(u[0], u[1], v[2]) for u,v in itertools.zip_longest(
        recurrence, readout, fillvalue=zero)]


def replay(rows, trace):
    def play(offset):
        h = (0,)*len(rows)
        history = []
        for j, (_,value,base) in enumerate(trace, 1):
            scores, winner, _ = r.score(rows,h,base)
            history.append(winner)
            if j < len(trace):
                h = r.update(rows,h,value+(offset if j==EDIT else 0))
        return history,h,scores
    a,h,u = play(0)
    b,g,v = play(-8)

    def first(p, q):
        return next((i for i,(x,y) in enumerate(zip(p,q,strict=True),1) if x!=y),0)
    x = (first(a,[t[0] for t in trace]),first(a,b),a[-1],b[-1],
         f.mechanism.margin(u),f.mechanism.margin(v))
    result = f.classify(x,TARGET,(5,0),False)
    del result['identical']
    result.update(state=h, altered_state=g, scores=u, altered_scores=v)
    return result


def generate():
    data = json.loads(r.source.SOURCE.read_bytes())
    pairs,donor = f.ancestry(data)
    paths = [f.chain(pairs,donor,2*UID+s) for s in (0,1)]
    trace = next(t[:TARGET] for uid,_,t in r.histories() if uid==UID)
    focal = f.pair_key(pairs[UID])

    @lru_cache(maxsize=None)
    def assay(key):
        out = f.sparse(key, trace, EDIT)
        check(out==f.dense(key,trace,EDIT),'replay drift')
        return f.classify(out,TARGET,(5,0),key==focal)

    def case(pair):
        return assay(f.pair_key(pair))

    def options(a,b):
        return [(x,y) for x in a for y in b]

    def records(key):
        return [dict(a=i//2,b=i%2,**case(p)) for i,p in enumerate(options(*key))]

    terminals = [l[-1] for l in paths]
    origins = [pairs[v//2] for v in terminals]
    check(tuple(origins[i][x%2] for i,x in enumerate(terminals))==pairs[UID],
          'donation provenance')
    check(not any(case((x,y))['joint'] for _,x,y in data['entry']), 'entry repertoire')
    entry = dict(ids=[x//2 for x in terminals], sides=[x%2 for x in terminals],
                 controllers=[case(x) for x in origins], donations=records(origins))

    grid = Counter()
    matches = []
    for i in range(data['first_child'], UID+1):
        parent = [pairs[donor[2*i+s]//2] for s in (0,1)]
        choices = options(*parent)
        check(pairs[i] == choices[2*(donor[2*i]%2)+donor[2*i+1]%2], 'transmission')
        p = sum(case(key)['joint'] for key in parent)
        q = sum(case(key)['joint'] for key in choices)
        found = case(pairs[i])['joint']
        grid[(p,q,int(found))] += 1
        if found:
            check(q>0,'impossible response')
            matches.append(dict(uid=i,matching_parents=p,options=q,
                                identical=case(pairs[i])['identical']))
    table = [dict(parents=p, options=q, births=grid[p,q,0]+grid[p,q,1],
                  observed=grid[p,q,1]) for p,q in itertools.product(range(3),range(5))]
    check(len(matches)==106 and sum(m['identical'] for m in matches)==105,
          "prior counts")
    check(sum(v['births'] for v in table)==UID-data['first_child']+1, "birth count")
    parents = [pairs[v[1]//2] for v in paths]
    other = {f.pair_key(p) for p in options(*parents) if not case(p)['joint']}
    check(len(other)==1, "more than one nonmatching pair")
    controls = dict(zip(NAME, [pairs[UID],*parents,other.pop()],strict=True))
    blocks = {k:r.decode(pair) for k,pair in controls.items()}
    hybrid = {}
    for (a,rec),(b,out) in itertools.product(blocks.items(), repeat=2):
        hybrid[a+'_'+b] = z = replay(recombine(rec,out),trace)
        if a==b:
            x = case(controls[a])
            check(all(z[k]==v for k,v in x.items() if k!='identical'), 'sham')
    trials = {}
    for i in range(len(blocks['child'])):
        for name in ('recurrence','readout'):
            ablated = list(blocks['child'])
            u,v,w = ablated[i]
            ablated[i] = (u,v,[0]*7) if name=='readout' else (0,[],w)
            trials[name+'_'+str(i+1)] = replay(ablated,trace)
    return dict(seed=data['seed'], focal=UID, entry=entry, grid=table, matches=matches,
                unique_pairs_tested=assay.cache_info().currsize, blocks=blocks,
                hybrids=hybrid, ablated=trials, plan=r.source.e.digest((f.HERE/'RETURN.md').read_bytes()))


def verify(record=False):
    body = (json.dumps(generate(),indent=2,sort_keys=True)+'\n').encode()
    path = f.HERE/'rebuild.json'
    if record:
        with path.open('xb') as stream:
            stream.write(body)
    check(body == path.read_bytes(), 'reconstruction drift')
    print("All transmissions verified through",UID)


if __name__ == '__main__':
    cli = f.argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    verify(cli.parse_args().record)
