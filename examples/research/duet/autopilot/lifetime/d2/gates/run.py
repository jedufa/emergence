"""Ablate effective terms, check training, and compare finite edit processes."""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import product
import json

from . import circuit as c

s, require = c.s, c.s.require
SCENARIOS = ('strict','eighth','neutral','uniform','priced')
TIMES = (0,1,4,16,64,256,1024,4096)
FIELDS = ('rank_optimum','net_optimum','positive','mean_net','mean_terms')


def neighbors(u):
    for i in range(11):
        step = 3**i
        digit = u // step % 3
        if digit > 0:
            yield u-step
        if digit < 2:
            yield u+step


def route(net, winners):
    nxt = dict.fromkeys(winners)
    queue = deque(nxt)
    while queue and c.ORIGIN not in nxt:
        u = queue.popleft()
        for v in neighbors(u):
            if v not in nxt and net[v] <= net[u]:
                nxt[v] = u
                queue.append(v)
    u = c.ORIGIN if c.ORIGIN in nxt else None
    path = []
    while u is not None:
        path.append([list(c.decode(u)), net[u]])
        u = nxt[u]
    return path


def classify(net,costs,tables,margins):
    train = list(s.cases())
    held = list(s.cases(False,12))

    @lru_cache(None)
    def score(code):
        a,t = divmod(code,4096)
        return sum(s.play(a,t,row)['net'] for row in held)

    out = {}
    for key, off in c.OFF.items():
        # Enumerate distinct effective vectors once, then include neutral copies.
        choices = [(0,) if i in off else (-1,0,1) for i in range(11)]
        indices = [c.encode(w) for w in product(*choices)]
        mult = 3**len(off)
        require(len(indices)*mult == c.ALL,'masked terms')
        best = max(map(net.__getitem__,indices))
        top = [u for u in indices if net[u]==best]
        u = min(top,key=lambda x:(costs[x],x))
        a,t = divmod(tables[u],4096)
        require(sum(s.play(a,t,row)['net'] for row in train)==best, 'training playback')
        tests = [score(z) for z in {tables[x] for x in top}]
        margin_counts = Counter(margins[x] for x in top)
        census = [dict(min_action=x,min_update=y,effective_optima=n)
                  for (x,y),n in sorted(margin_counts.items())]
        out[key] = dict(effective=len(indices),unique_tables=len({tables[x] for x in indices}),
                        best=best, optimal_with_copies=len(top)*mult,optimal=len(top),
                        best_tables=len(set(tables[v] for v in top)),
                        fewest=costs[u], weights=list(c.decode(u)),A=a,T=t,
                        margins=census, strict=sum(n for (x,y),n in margin_counts.items() if x*y),
                        delay12_range=[min(tests),max(tests)])
    return out


def early(net,costs,fitness,accept,limit):
    # Independent scatter check, retaining all rejected proposals explicitly.
    mass = {c.ORIGIN:1.}
    for _ in range(limit):
        result = defaultdict(float)
        for u, weight in mass.items():
            kept = weight
            for v in neighbors(u):
                rate = 1 if fitness[v]>fitness[u] else accept if fitness[v]==fitness[u] else 0
                if rate:
                    delta = weight*rate/22
                    kept -= delta
                    result[v] += delta
            result[u] += kept
        mass = result
    top, value = max(fitness), max(net)
    return [sum(weight*func(u) for u,weight in mass.items()) for func in (
        lambda u: fitness[u]==top, lambda u: net[u]==value,
        lambda u: net[u]>0,net.__getitem__,costs.__getitem__)]


def read_flow(lines,net,costs,turns):
    raw = lines.splitlines()
    require(len(raw)==len(TIMES)*len(SCENARIOS),'missing flow')
    out = {}
    priced = [32*e-turns*n for e,n in zip(net,costs,strict=True)]
    for line,(name,step) in zip(raw,product(SCENARIOS,TIMES),strict=True):
        i,k,*rest = line.split()
        require((SCENARIOS[int(i)],int(k))==(name,step),'wrong horizon')
        values = list(map(float,rest))
        require(all(0 <= x <= 1+1e-10 for x in values[:3]), 'probability')
        require(min(net)-1e-8 <= values[3] <= max(net)+1e-8 and 0 <= values[4] <= 11, 'mean')
        if step <= 4 and name != 'uniform':
            rate = dict(strict=0,eighth=0.125,neutral=1,priced=1)[name]
            ref = early(net,costs,priced if name=='priced' else net,rate,step)
            require(all(abs(a-b)<1e-8 for a,b in zip(values,ref,strict=True)), 'scatter check')
        if step==0 and name == 'uniform':
            require(abs(values[3]-sum(net)/len(net)) < 1e-8, 'uniform origin')
        out.setdefault(name,{})[str(step)] = dict(zip(FIELDS,(round(x,9) for x in values),strict=True))
    return out, max(priced)


def investigate(saved=None):
    net,costs,tables,margins,ledger = c.landscape()
    require(ledger==json.loads((s.HERE/'results.json').read_text())['ledger_sha256'], 'prior ledger')
    turns = sum(map(len,s.cases()))
    full = classify(net,costs,tables,margins)
    best = full['full']['best']
    top = [i for i,e in enumerate(net) if e==best]
    lines = c.propagate(net,costs,turns) if saved is None else saved
    flow, price = read_flow(lines,net,costs,turns)
    return dict(training_ticks=turns,classes=full,neutral_route=route(net,top),process=flow,
                best_wiring_numerator=price,unit_fixed_overhead=best-turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--first-flow',type=c.Path)
    args = parser.parse_args()
    require(args.first_flow is None or args.record,'independent replay must compute flow')
    out = investigate(args.first_flow.read_text() if args.first_flow else None)
    path = c.HERE/'results.json'
    if args.record:
        with path.open('x') as stream:
            stream.write(json.dumps(out,indent=2)+'\n')
    require(out==json.loads(path.read_text()),'probability or classification drift')
    for key,row in out['classes'].items():
        print(key,*(row[k] for k in ('best','optimal','fewest','strict','delay12_range')))
    print(out['classes']['full']['weights'],out['neutral_route'])
    for key,rows in out['process'].items():
        print(key, rows['4096'])


if __name__ == '__main__':
    main()
