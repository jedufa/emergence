"""When could the third-row comparator still be assembled from surviving strands?"""
from collections import Counter, defaultdict
from itertools import product
from examples.research.duet.experience.duplication.lineage.routes import analyze as routes

need=routes.need
END=14400


def compatible(a,b):
    # C = -1 requires x, v, w all nonzero. B = 1 then has exactly
    # one contributor. Test the two possibilities directly.
    x,y,v,t,u,w=map(routes.sign,routes.sums(a,b))
    return t==0 and x*v*w==-1 and ((u==x and y==0) or (u==0 and y==w))


def graph(profiles):
    return {s:{t for t in profiles if compatible(s,t)} for s in profiles}


def candidate_count(row):
    return sum(compatible(routes.decode(row['a_'+str(i)]),routes.decode(row['b_'+str(j)]))
               for i,j in product((0,1),repeat=2))


def export(people,link):
    enter=defaultdict(list)
    exit_at=defaultdict(list)
    extra=[]
    last_mating=0
    for p in people.values():
        enter[p['step']].append(p['pair'])
        if p['dead']:
            exit_at[p['last']].append(p['pair'])
        if not p['step']:
            continue
        a,b=[people[p['parent_'+k]] for k in 'ab']
        if any(compatible(s,t) for s,t in product(a['pair'],b['pair'])):
            last_mating=max(last_mating,p['step'])
            if 'change' not in (p['group'],a['group'],b['group']):
                extra.append(link(p,people))

    # Process deaths before entering the newborns at the end of each step.
    # A reproducing parent is alive after giving birth, so these frequencies
    # can never acquire a new type absent from the previous complete state.
    types=sorted(set(s for pair in enter[0] for s in pair))
    neighbors=graph(types)
    counts=Counter()
    lost={}
    live=Counter()
    distinct=0
    def pairs_with_others(pair):
        return sum(counts[t] for s in pair for t in neighbors[s])
    last=last_free=-1
    stats=[]
    history=[]
    for step in range(END+1):
        for pair in exit_at[step]:
            live[pair]-=1
            counts.subtract(pair)
            distinct-=pairs_with_others(pair)
            need(live[pair]>=0 and all(counts[s]>=0 for s in pair),'phantom death')
        for pair in enter[step]:
            need(not any(s in lost for s in pair),'lost profile reappeared')
            distinct+=pairs_with_others(pair)
            live[pair]+=1
            counts.update(pair)
        for pair in exit_at[step]:
            for s in pair:
                if not counts[s]:
                    lost.setdefault(s,step)
        # Permissive count includes two uses of a single surviving strand.
        if step==0 or exit_at[step] or enter[step]:
            free=any(counts[s] and any(counts[t] for t in neighbors[s]) for s in counts)
        need(distinct>=0 and (not distinct or free),'impossible crossing count')
        if distinct:
            last=step
        if free:
            need(last_free==step-1,'non-monotone genetic possibility')
            last_free=step
        stats.append(distinct)
        history.append(counts.copy())
    need(0<=last<=last_free<END,'closure not observed')
    births=[p for p in people.values() if p['group']=='change']
    steps=sorted({0,64,256,512,1024,END,last,last+1,last_free,last_free+1,
                  max(p['step'] for p in births),max(p['last'] for p in births),
                  last_mating-1,last_mating})
    result=[dict(profile=routes.encoded(s),lost=lost.get(s,0),
                 **{'at_'+str(t):history[t][s] for t in steps}) for s in types]
    summary=checkpoints(result,births)
    need(all(r['crosses']==stats[r['after']] for r in summary),'independent crossing recount')
    return {'profiles.csv':result,'access.csv':summary,'other_matings.csv':extra}


def checkpoints(rows,agents):
    # From physical strand frequencies alone, count ordered compatible pairs.
    # Remove same-copy terms and each expressing agent's two ordered within-
    # agent pairs. Divide by two for unordered parental pairs.
    profiles={routes.decode(r['profile']):r for r in rows}
    neighbors=graph(profiles)
    steps=sorted(int(k[3:]) for k in rows[0] if k.startswith('at_'))
    out=[]
    for t in steps:
        n={s:r['at_'+str(t)] for s,r in profiles.items()}
        need(all(v>=0 and bool(v)==(t<(profiles[s]['lost'] or END+1)) for s,v in n.items()),
             'profile extinction date')
        ordered=sum(n[s]*sum(n[u] for u in neighbors[s]) for s in n)
        same=sum(n[s] for s in n if s in neighbors[s])
        focal=sum(a['step']<=t<a['last'] for a in agents)
        twice=ordered-same-2*focal
        need(twice>=0 and not twice%2 and not sum(n.values())%2,'diploid pair count')
        out.append(dict(after=t,living=sum(n.values())//2,expressing=focal,
                        distinct_profiles=sum(v>0 for v in n.values()),crosses=twice//2,
                        possible_with_copies=int(ordered>0)))
    return out


def check(tables,agents,links):
    profiles=tables['profiles.csv']
    summary=tables['access.csv']
    other=tables['other_matings.csv']
    known=Counter(s for row in routes.read(routes.HERE/'data/fork.csv')
                  for s in (row['left'],row['right']))
    need(len(profiles)==len(known) and {r['profile']:r['at_0'] for r in profiles}==known,
         'wrong starting profiles')
    need(summary==checkpoints(profiles,agents),'access reconstruction')
    need(summary[0]['crosses']==12418 and summary[-1]['living']==480,'historical checkpoints')
    # A type is present continuously from the fork to its recorded loss.
    dates={routes.decode(r['profile']):r['lost'] or END+1 for r in profiles}
    cutoff=max(min(dates[a],dates[b]) for a,b in product(dates,repeat=2) if compatible(a,b))
    need(cutoff==min(r['after'] for r in summary if not r['possible_with_copies']),
         'irreversible cutoff')
    need(all('change' not in (r['a_group'],r['b_group'],r['group']) and candidate_count(r)
             for r in other),'other mating definition')
    births=links+other
    need(len({r['child'] for r in births})==len(births),'duplicate opportunities')
    for r in births:
        for i in 'ab':
            for j in ('0','1'):
                need(r['step']<dates[routes.decode(r[i+'_'+j])],'lost parental profile')
        pair=tuple(routes.decode(r[k+'_'+str(r[k+'_strand'])]) for k in 'ab')
        motor=list(map(int,r['motor'].split()))
        need(len(motor)==7 and motor[5]-motor[0]==routes.vote(*pair),'child output contrast')
        outcome=compatible(*pair)
        need(outcome==(r['group']=='change'),'child compatibility')
    need(sum(candidate_count(r) for r in births)==75 and
         sum(r['group']=='change' for r in births)==21,'opportunity count')
    # Post hoc check of the only possible reassemblies from parents
    # who do not express the comparison in their own paired genomes.
    siblings=[r for r in births if 'change' not in (r['a_group'],r['b_group']) and candidate_count(r)]
    need(len(siblings)==6 and len({r['motor'] for r in siblings})==1,'sibling count or motors')
    for r in siblings:
        need((r['a'],r['b'])==(169683,169698) and r['a_0']==r['a_1'],'sibling parent pair')
        a=routes.decode(r['a_0'])
        b,c=map(routes.decode,[r['b_0'],r['b_1']])
        need(b[2:]==c[2:] and (a[1],b[1],c[1])==(1,-1,-2) and
             routes.polynomial(a,b)==(0,0,0) and routes.polynomial(a,c)==(0,1,-1),
             'sibling separation')
    print('Last possible birth among realized matings',max(r['step'] for r in births if candidate_count(r)),
          'no surviving profile pair after',cutoff)
