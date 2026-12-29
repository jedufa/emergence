"""Price one additional semantic rule bit on all qualifying confirmation draws."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confirmation import check as confirm
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.theory import rules

HERE=Path(__file__).parent
g,c,exact=confirm.g,confirm.c,confirm.exact
check=c.check
PIN='39079feac67eee02fd079a0c40f29afe0b93869a23fbd469399e41ade4a337e3'
HORIZON=384
PRICES=[(x,0) for x in range(49)]+[(0,w) for w in range(2,129,2)]+[(2,8)]
COLUMNS='lives survived ticks signed correct returns hits gathers harmful writes write_deaths cost16 net16'.split()


def sample():
    """Stream all shards, keeping the frozen final slow, duplicated-arm denominator."""
    digest=sha256()
    draws={}
    for path in sorted((g.HERE/'ledger').glob('*.txt')):
        raw=path.read_bytes()
        digest.update(raw)
        for line in raw.splitlines():
            if line.split(b' ',4)[1:4]!=[b'1',b'1',b'65536']:
                continue
            r=c.decode(line.decode('ascii'))
            check(r['id'] not in draws,'duplicate')
            draws[r['id']]=r['draw']
    check(digest.hexdigest()==PIN and set(draws)==set(range(g.START,g.END)),'wrong sample')
    selected={i:confirm.initial(x) for i,x in draws.items() if x is not None and exact.classify(x)==2}
    check(all(exact.universal(draws[i],label) for i,label in selected.items()),'certificate')
    saved=json.loads((g.HERE/'results.json').read_bytes())['groups']['1_1_65536']
    check(saved['exact']==sorted(selected) and len(selected)==81,'cohort changed')
    return dict(ledger=PIN,assigned=len(draws),extinct=sum(x is None for x in draws.values()),
                labels=selected)


def tapes(rate):
    """Offer indices 0,1,2 encode minus, blank, plus. All quartets share a cue tape."""
    for i in range(32):
        rng=Random(f'd2-extra-price-v1/{i}')
        rows=[]
        while len(rows)<HORIZON:
            rows.append((rng.choice((0,2)),False))
            if rng.randrange(5)==0:
                rows.append((1,rng.randrange(16)<rate))
        for sign,mode in product((0,2),(False,True)):
            world=[]
            for j,(cue,switch) in enumerate(rows[:HORIZON]):
                if cue==1:
                    mode^=switch
                    if mode:
                        sign=2-sign
                world.append((cue,cue==sign,j>0 and rows[j-1][0]==1,switch))
            yield world


def payload(worlds):
    return b''.join(bytes(48+2*cue+paid for cue,paid,_,_ in world)+b'\n' for world in worlds)


def signed_rule(rule,start):
    """Build observable transition tables. Semantic bit 1 is the gap hypothesis."""
    def edge(s,q,rise):
        if rule in ('hold','flip'):
            # Compute the same hypothesis change, but suppress its effect on preference.
            if q==1:
                return s^int(rule=='flip')
            return s^(3 if rules.action(s,q-1) and not rise else 0)
        return rules.advance(rule,s,q-1,rise)
    def row(s,q):
        take=rules.action(s,q-1)
        return take,edge(s,q,0),edge(s,q,take)
    return start,tuple(tuple(row(s,q) for q in range(3)) for s in range(8 if rule=='odd' else 4))


def traces(worlds,program):
    """Generate exact event prefixes through the first free death, before pricing."""
    initial,table=program
    for world in worlds:
        s=initial
        net=writes=signed=correct=returns=hits=gathers=bad=0
        path=[]
        for q,good,resume,_ in world:
            take,miss,gain=table[s][q]
            delta=-1-take+take*(8 if good else -8)
            net+=delta
            signed+=q!=1
            right=take==good
            correct+=q!=1 and right
            returns+=resume
            hits+=resume and right
            gathers+=take
            bad+=take and not good
            after=(gain if delta>0 else miss) if net>-64 else s
            write=(s^after)&2!=0
            writes+=write
            path.append((net,writes,write,signed,correct,returns,hits,gathers,bad))
            if net<=-64:
                break
            s=after
        yield path


def charge(paths,h16,w):
    """Stop at the first insolvency. An unpaid final update is never made."""
    check(0<=h16<96 and w>=0,'prices change the observation alphabet')
    totals=[0]*len(COLUMNS)
    for path in paths:
        died_on_write=False
        for t,row in enumerate(path,1):
            net,writes,changed=row[:3]
            cost=h16*t+16*w*writes
            live=16*(64+net)>cost
            if not live:
                if changed:
                    if 16*(64+net)>cost-16*w:
                        died_on_write=True
                    else:
                        writes-=1
                        cost-=16*w
                break
        _,_,_,signed,correct,returns,hits,gathers,bad=row
        result=(1,live,t,signed,correct,returns,hits,gathers,bad,writes,died_on_write,cost,16*net-cost)
        totals=[x+y for x,y in zip(totals,result,strict=True)]
    return totals


def oracle(exe,worlds):
    args=subprocess.check_output([exe],input=payload(worlds))
    count,positive,best,ties,a,x,b,y=map(int,args.split())
    def row(mask,v):
        return tuple(((mask>>j)&1,(v>>(2*j))&1,(v>>(2*j+1))&1) for j in range(3))
    replay=charge(traces(worlds,(0,(row(a,x),row(b,y)))),0,0)
    check(count==104**2 and replay[-1]==16*best,'oracle mismatch')
    return dict(class_size=count,positive=positive,best=best,ties=ties,
                rows=[[a,x],[b,y]],replay=replay)


def weighted(panels,weights):
    return [sum(weight*x for weight,x in zip(weights,col,strict=True))
            for col in zip(*panels,strict=True)]


def crossings(points,axis):
    """Report each strict win to tie/loss transition, or reverse, in grid coordinates."""
    group=[(k[axis],v['margin16']) for k,v in zip(PRICES,points,strict=True) if k[1-axis]==0]
    return [[a,b] for (a,x),(b,y) in zip(group,group[1:]) if (x>0)!=(y>0)]


def panel(exe,rate,labels):
    worlds=list(tapes(rate))
    data=payload(worlds)
    bound=oracle(exe,worlds)
    count=Counter(labels.values())
    weights=[count[i] for i in range(4)]
    starts=[weights[0]+weights[2],weights[1]+weights[3]]
    points=[dict() for _ in PRICES]
    free={}
    for rule in ('switch','hold','flip','odd'):
        arms=4 if rule in ('switch','odd') else 2
        for start in range(arms):
            paths=list(traces(worlds,signed_rule(rule,start)))
            free[f'{rule}{start}']=charge(paths,0,0)
            if rule=='odd':
                continue
            for point,(h,w) in zip(points,PRICES,strict=True):
                score=charge(paths,h,w)
                point.setdefault(rule,[]).append(score)
    for k,item in zip(PRICES,points,strict=True):
        item['h16'],item['w']=k
        item['tracker']=weighted(item['switch'],weights)
        item['blind_hold']=weighted(item.pop('hold'),starts)
        item['blind_flip']=weighted(item.pop('flip'),starts)
        item['margin16']=item['tracker'][-1]-16*bound['best']*len(labels)
    for key,v in free.items():
        if key.startswith(('hold','flip')):
            check(v[-1]<=16*bound['best'],'oracle missed simple rival')
    opportunities=Counter(lives=len(worlds))
    for world in worlds:
        for q,good,resume,switch in world:
            opportunities['ticks']+=1
            opportunities['signed']+=q!=1
            opportunities['returns']+=resume
            opportunities['switches']+=switch
    return dict(tapes=sha256(data).hexdigest(),opportunities=opportunities,oracle=bound,
                free=free,grid=points,h16_crossings=crossings(points,0),w_crossings=crossings(points,1))


def run():
    data=sample()
    data['plan']=sha256((HERE/'PLAN.md').read_bytes()).hexdigest()
    data['columns']=COLUMNS
    with TemporaryDirectory() as tmp:
        exe=Path(tmp)/'rivals'
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O3',HERE/'oracle.cpp','-o',exe],check=True)
        for label,rate in [('slow',1),('unpredictable',8)]:
            data[label]=panel(exe,rate,data['labels'])
    return data


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
