"""Post hoc replay of the finite signed search, partitioned by local behavior."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile

from ..gates import circuit as c
from .signature import BLANK, GROUPS, identify

HERE = Path(__file__).resolve().parent
s, check = c.s, c.s.require
SCENARIOS = ('eighth', 'neutral', 'uniform')
TIMES = (0,1,2,4,16,64,256,1024,4096)


def classify(tables):
    by_table = {t:identify(*divmod(t,4096)) for t in set(tables)}
    return [by_table[t] for t in tables]


def ledger(tag, rows):
    """Count opportunity costs directly from a preference, independent of signed sums."""
    initial, mode = tag
    bad = missed = good = ticks = 0
    for row in rows:
        h = -1
        for obs in row:
            ticks += 1
            x, pays = obs//2-1, obs%2
            if x == 0:
                h = BLANK[mode][int(h>0)]
            elif x != -initial*h:
                missed += pays
            elif pays:
                good += 1
            else:
                bad += 1
                h = -h
    return dict(net=5*good-7*bad-ticks, missed=missed, bad=bad)


def census(tags, net, tables, costs):
    groups = defaultdict(list)
    for i,tag in enumerate(tags):
        check((tag is not None)==(net[i]>0), 'signature versus positive return')
        if tag is not None:
            groups[tag].append(i)
    check(set(groups)==set(GROUPS), 'missing class')
    domains = dict(train=list(s.cases()), gap1=list(s.cases(False,1)), gap12=list(s.cases(False,12)))
    out = []
    for tag in GROUPS:
        indices = groups[tag]
        codes = {tables[i] for i in indices}
        block = dict(initial=tag[0], blank=tag[1], circuits=len(indices), tables=len(codes),
                     fewest_terms=min(costs[i] for i in indices))
        for name,rows in domains.items():
            entry = ledger(tag,rows)
            for code in codes:
                a,t = divmod(code,4096)
                check(sum(s.play(a,t,row)['net'] for row in rows)==entry['net'], 'signature playback')
            block[name] = entry
        check(all(net[i]==block['train']['net'] for i in indices), 'training return')
        out.append(block)
    return out


def topology(tags, net, costs, turns):
    # Check every legal nondecreasing edge out of a matching circuit.
    first = Counter()
    accepted = 0
    for i,tag in enumerate(tags):
        if tag is None and i!=c.ORIGIN:
            continue
        w = c.decode(i)
        for j,d in product(range(11),(-1,1)):
            if abs(w[j]+d)>1:
                continue
            v = c.encode((*w[:j], w[j]+d, *w[j+1:]))
            if i==c.ORIGIN:
                first[net[v]] += 1
                check(net[v]<=net[i] and 32*(net[v]-net[i])<turns*costs[v], 'fixed scenarios')
            elif net[v]>=net[i]:
                accepted += 1
                check(tags[v][0]==tag[0], 'orientation changed')
                if tag[1]=='keep':
                    check(tags[v]==tag, 'retention lost')
    check(len(net)==3**11 and sum(first.values())==22 and costs[c.ORIGIN]==0, 'origin')
    check(net[c.ORIGIN]==-turns and max(net)>0, 'blank versus best')
    check(max(32*n-turns*k for n,k in zip(net,costs,strict=True))>-32*turns, 'priced best')
    return dict(first_edits=sorted([n,k] for n,k in first.items()), accepted_from_matches=accepted)


def propagate(net, costs, tags):
    data = ''.join(f'{n} {cost} {GROUPS.index(g) if g else -1}\n'
                   for n,cost,g in zip(net,costs,tags,strict=True))
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/'transfers'
        subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',
                        HERE/'transfers.cpp','-o',exe], check=True)
        return subprocess.check_output([exe], input=data, text=True)


def parse(text, reference):
    count,*lines = text.splitlines()
    improving,neutral = map(int,count.split())
    result = {key:[] for key in SCENARIOS}
    for line,(step,index) in zip(lines,product(TIMES,range(3)),strict=True):
        k,j,*fields = line.split()
        check((int(k),int(j))==(step,index), 'horizon')
        top,positive,energy,terms,*bins = map(float,fields)
        check(len(bins)==len(GROUPS) and all(0<=p<=1 for p in bins), 'signatures')
        check(abs(sum(bins)-positive)<1e-12 and abs(bins[0]-top)<1e-12, 'partition')
        key = SCENARIOS[index]
        if step!=2:
            orig = reference[key][str(step)]
            for name,value in [('rank_optimum',top), ('net_optimum',top), ('positive',positive),
                               ('mean_net',energy), ('mean_terms',terms)]:
                check(abs(value-orig[name])<5.1e-10, 'original probability flow')
        elif key!='uniform':
            # One viable order for each of the two minimal signed pairs.
            direct = (1/8 if key=='eighth' else 1)/22**2
            check(abs(top-direct)<1e-14 and abs(bins[4]-direct)<1e-14
                  and abs(positive-2*direct)<1e-14, 'two steps')
        keep = sum(p for p,(_,mode) in zip(bins,GROUPS,strict=True) if mode=='keep')
        result[key].append([step, round(positive,9), round(keep,9), *(round(p,9) for p in bins)])
    return dict(improving_edges=improving, neutral_edges=neutral,
                columns=['step','all_matches','keep_either'] +
                        [f'{"plus" if x==1 else "minus"}_{mode}' for x,mode in GROUPS], flow=result)


def audit():
    net,costs,tables,_,digest = c.landscape()
    check(digest==json.loads((s.HERE/'results.json').read_text())['ledger_sha256'], 'prior ledger')
    tags = classify(tables)
    groups = census(tags,net,tables,costs)
    turns = sum(map(len,s.cases()))
    graph = topology(tags,net,costs,turns)
    ref = json.loads((c.HERE/'results.json').read_text())['process']
    for key in ('strict','priced'):
        check(all(v['positive']==v['rank_optimum']==v['net_optimum']==v['mean_terms']==0
                  and v['mean_net']==-turns for v in ref[key].values()), 'fixed mass')
    return dict(groups=groups, **graph, **parse(propagate(net,costs,tags), ref))


if __name__ == '__main__':
    report = audit()
    check(report==json.loads((HERE/'results.json').read_text()), 'audit failed')
    for key,rows in report['flow'].items():
        print(key, dict(zip(report['columns'],rows[-1],strict=True)))
