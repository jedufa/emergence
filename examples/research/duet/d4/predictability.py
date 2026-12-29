"""Transfer inherited W32 controllers with equal site-level ranks but different temporal order."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import subprocess
import time

from . import audit, functional, portability, run as r
from .garden_verify import draw, fee_draw, fold

DESIGN=r.HERE/'predictability.md'
OLD={'discovery':'1141044428','replication':'1150340351'}
EXCEPTION='1169510073'
CLOCKS=('grouped','interleaved')
READINGS=('intact','latest','two','silent','opposite')
END='ticks alive earned lost gathers risk good bad paid'.split()
COUNTS=END+' living energy moves travel attacks altered eligible switched favor avoid diverged'.split()
DIFF='alive_up alive_down living_up living_down'.split()
KEYS='cohort seed map schedule mode hazards equal_adjacent trials'.split()


def inputs(root):
    parents={}
    starts=[]
    for tag in [*OLD,*('b%02d'%j for j in range(1,9))]:
        folder=r.HERE/'data'/tag/'structure' if tag in OLD else root/tag
        src,rows=functional.inputs(folder,tag)
        parents[tag]=r.digest(src)
        if tag in OLD:
            keep={OLD[tag]}
        else:
            parents[tag+'_counts']=r.digest(folder/'circuits.csv')
            keep={x['seed'] for x in audit.rows(folder/'circuits.csv')
                  if x['phase']=='entry' and x['arm']=='rotating_scattered' and int(x['narrow'])}
        subset=[x for x in rows if x['seed'] in keep]
        r.require(len(subset)==len(keep) and all(int(x['entry_active'])>=16 for x in subset),'coverage')
        starts.extend((tag,x) for x in subset)
    seeds=[x['seed'] for _,x in starts]
    r.require(EXCEPTION in seeds and len(set(seeds))==len(starts)==20,'eligibility')
    return parents,starts


def fields(x,m):
    key=int(x['field']),1
    def order(n,domain):
        p=list(range(n))
        for j in range(n,1,-1):
            attempt=0
            while True:
                u=fold(draw(key,domain,j-1,attempt))
                if u>=2**32%j:
                    break
                attempt+=1
            p[j-1],p[u%j]=p[u%j],p[j-1]
        return p
    sites,ring=order(1024,0xd4000040+m),order(256,0xd4000004)
    bad=[int(fold(draw(key,0xd4000001,p,0))%1024<384) for p in ring]
    indices=[ring.index(16*(s//64)+(s%32)//2) for s in sites]
    vectors=[bytes(bad[(p+i)%256] for p in indices) for i in range(24)]
    r.require(all(sum(a)==4*sum(bad) for a in vectors),'hazard count')
    a=[i//8 for i in range(192)]
    b=[i%24 for i in range(192)]
    r.require(sorted(a)==sorted(b) and a[0]==b[0],'different orientation exposures')
    def equal(i,j):
        return 1024 if i==j else sum(u==v for u,v in zip(vectors[i],vectors[j]))
    return [(sum(vectors[0]),sum(equal(i,j) for i,j in zip(seq,seq[1:])),
             [vectors[i] for i in seq]) for seq in (a,b)]


def path(lines,mode,width,site,fees,risk,trait,terrain,reference):
    y=Counter()
    trace=[]
    energy,health,bite,cost=30,100,0,0
    for t in range(192):
        step=tuple(map(int,next(lines).split()))
        src,stock,bad,fee,a,meal,extra,e,hp,live,altered,other=step
        r.require(site==src and 0<=a<=6 and 0<=stock<=159 and fee==int(fees[t]<width)
                  and bad==risk[t][src] and altered in (0,1),'matched start, charge or rank')
        dr,dc=((0,0),(-1,0),(0,1),(1,0),(0,-1),(0,0),(0,0))[a]
        site=32*((src//32+dr)%32)+(src+dc)%32
        move=1<=a<=4
        r.require(extra==(1+terrain[site]+(trait(1)&1) if move else 0)
                  and meal==((1-2*bad)*min(stock,4+(trait(2)&3)) if a==5 else 0)
                  and e==energy-fee-(a!=0)-extra+meal and hp<=health
                  and live==(e>0 and hp>0),'physics')
        k=abs(bite)
        eligible=t>=2 and k>cost and energy+cost-k>0 and energy+cost+k<=1023
        probe=mode in ('intact','opposite') and eligible
        r.require((0<=other<=6 if probe else other==-1) and
                  (not altered or (width and t and mode!='intact' and
                                   (mode!='opposite' or eligible))), 'readout')
        if mode!='intact' and not y['diverged']:
            r.require(t<len(reference) and reference[t][:4]==step[:4],'non-matching path')
            if a!=reference[t][4]:
                r.require(altered,'action divergence without score change')
                y['diverged']=1
            else:
                r.require(reference[t][:10]==step[:10],'unmatched physical outcome')
            if mode=='opposite' and eligible:
                r.require(reference[t][4]==other and reference[t][-1]==a,'reversal did not commute')
        if probe:
            actual,reverse=(a,other) if mode=='intact' else (other,a)
            gain,loss=(actual,reverse) if bite>0 else (reverse,actual)
            y.update(eligible=1,switched=int(a!=other),favor=int(gain==5!=loss),
                     avoid=int(loss==5!=gain))
        y.update(ticks=1,earned=max(0,meal),lost=max(0,-meal),gathers=int(a==5),risk=bad,
                 good=int(meal>0),bad=int(meal<0),paid=fee,moves=int(move),travel=int(move)+extra,
                 attacks=int(a==6),altered=altered)
        trace.append(step)
        energy,health,bite,cost=e,hp,meal,1+fee
        if not live:
            break
    y.update(alive=live,energy=e,living=live*e)
    r.require(next(lines).split()==[b'end',*(str(y[k]).encode() for k in END)]
              and (mode=='intact' or y['diverged'] or len(trace)==len(reference)),'summary')
    return y,trace


def one(exe,tag,x,source,tape):
    seed=x['seed']
    for name in ('entry','entry.prior'):
        r.require(r.digest(source/name)==x[name.replace('.','_')+'_sha256'],'donor frame')
    frame=(source/'entry').read_bytes()
    sites,donors=portability.sample(frame,x)
    payload=' '.join(map(str,sites))+'\n'+''.join(f'{j} {u}\n' for j,u,_ in donors)
    raw=subprocess.check_output([exe,source/'entry',seed,x['field']],input=payload.encode(),timeout=1200)
    if tape.exists():
        r.require(raw==tape.read_bytes(),'build drift')
        return []
    tape.write_bytes(raw)
    lines=iter(raw.splitlines())
    fees=[[fee_draw(int(seed),5+i,t) for t in range(192)] for i in range(4)]
    rows=[]
    for m in (0,1):
        for clock,(bad,equal,risk) in zip(CLOCKS,fields(x,m),strict=True):
            totals={mode:Counter() for mode in READINGS}
            for rank,(j,_,width) in enumerate(donors):
                def trait(locus):
                    return abs(unpack_from('<h',frame,249088+2*(512*locus+j))[0])
                for i,site in enumerate(sites):
                    r.require(next(lines).split()==[b'case',*(str(v).encode() for v in
                              (m,int(clock=='grouped'),rank,i,width))],'trial order')
                    ref=[]
                    for mode in READINGS:
                        y,trace=path(lines,mode,width,site,fees[i],risk,trait,frame[21696:22720],ref)
                        if mode=='intact':
                            ref=trace
                            baseline=y
                        totals[mode].update(y)
                        for k in ('alive','living'):
                            totals[mode][k+'_up']+=baseline[k]>y[k]
                            totals[mode][k+'_down']+=baseline[k]<y[k]
            for mode,data in totals.items():
                rows.append(dict(cohort=tag,seed=seed,map=m,schedule=clock,mode=mode,
                                 hazards=bad,equal_adjacent=equal,trials=64,
                                 **{k:data[k] for k in COUNTS+DIFF}))
    r.require(next(lines,None) is None,'unassigned trial')
    return rows


def provenance(root):
    parents,starts=inputs(root)
    return dict(parents=parents,design=r.digest(DESIGN),native=r.digest(r.HERE/'predictability.cpp'),
                sampling=r.digest(r.HERE/'portability.py'),driver=r.digest(Path(__file__))),starts


def check(root,folder):
    info,starts=provenance(root)
    rec=r.assist.load(folder/'receipt.json')
    file=folder/'populations.csv'
    r.require(all(rec[k]==v for k,v in info.items()) and rec['table']==r.digest(file)
              and rec['main']['tapes']==rec['alt']['tapes']
              and rec['main']['binary']!=rec['alt']['binary'],'provenance')
    rows=iter(audit.rows(file))
    by={}
    count=0
    for tag,x in starts:
        seed=x['seed']
        cells={clock:{mode:Counter() for mode in READINGS} for clock in CLOCKS}
        for m in (0,1):
            for clock,(bad,equal,_) in zip(CLOCKS,fields(x,m),strict=True):
                for mode in READINGS:
                    row=next(rows)
                    r.require(list(row)==KEYS+COUNTS+DIFF and [row[k] for k in KEYS]==
                              [tag,seed,str(m),clock,mode,str(bad),str(equal),'64'],'allocation')
                    z={k:int(row[k]) for k in COUNTS+DIFF}
                    t,n=z['ticks'],z['alive']
                    r.require(all(v>=0 for k,v in z.items() if k!='energy') and n<=64
                              and 192*n+64-n<=t<=192*64 and z['good']+z['bad']<=z['gathers']
                              and z['gathers']+z['moves']+z['attacks']<=t
                              and max(z['paid'],z['risk'],z['altered'],z['eligible'])<=t
                              and z['favor']+z['avoid']<=z['switched']<=z['eligible']
                              and z['good']<=z['earned']<=7*z['good']
                              and z['bad']<=z['lost']<=7*z['bad']
                              and 2*z['moves']<=z['travel']<=6*z['moves']
                              and z['energy']==64*30+z['earned']-z['lost']-z['gathers']
                                  -z['travel']-z['attacks']-z['paid']
                              and z['living']>=n and (n or not z['living'])
                              and (mode in ('intact','opposite') or not z['eligible']), 'physical rows')
                    if mode=='intact':
                        ref=z
                        r.require(not z['diverged'] and not z['altered'],'intact reference')
                    r.require(ref['alive']-n==z['alive_up']-z['alive_down'] and
                              max(z['alive_up']+z['alive_down'],z['living_up']+z['living_down'])
                              <=z['diverged']<=64 and z['diverged']<=z['altered'] and
                              (z['diverged'] or ref['living']==z['living']), 'paired outcomes')
                    cells[clock][mode].update(z)
                    count+=64
        def advantage(clock):
            group=cells[clock]
            return {k:group['intact'][k]-group['latest'][k] for k in ('alive','living')}
        g,f=map(advantage,CLOCKS)
        by[seed]=dict(grouped=g,interleaved=f,
                      prediction=all(g[k]>0 and g[k]>f[k] for k in g),cells=cells)
    r.require(next(rows,None) is None and count==25600,'extra or missing transfers')
    selected=[*OLD.values(),EXCEPTION]
    others=[x for s,x in by.items() if s not in selected]
    summary={}
    for clock in CLOCKS:
        for k in ('alive','living'):
            values=[q[clock][k] for q in others]
            summary[clock+'_'+k]=[sum((v>0)-(v<0)==d for v in values) for d in (-1,0,1)]
    return dict(trials=count,selected=selected,others=len(others),other_directions=summary,
                other_pass=sum(q['prediction'] for q in others),
                decisions=sum(y['ticks'] for x in by.values() for g in x['cells'].values()
                              for y in g.values()),sources=by)


def run(root,frames,work):
    info,starts=provenance(root)
    r.require(not work.is_relative_to(r.REPO) and not frames.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    (work/'tapes').mkdir()
    rows=[]
    for mode in ('main','alt'):
        exe=r.build(work,mode,'predictability.cpp')
        begin=time.monotonic()
        h=sha256()
        for i,(tag,x) in enumerate(starts,1):
            tape=work/'tapes'/x['seed']
            rows.extend(one(exe,tag,x,frames/x['seed'],tape))
            h.update(bytes.fromhex(r.digest(tape)))
            print(mode,i,round(time.monotonic()-begin,1),flush=True)
        info[mode]=dict(sources=r.digest(exe.with_suffix('.sources')),
                        binary=r.digest(exe),tapes=h.hexdigest())
    r.table(work/'populations.csv',rows)
    info['table']=r.digest(work/'populations.csv')
    r.emit(work/'receipt.json',info)
    r.emit(work/'audit.json',check(root,work))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('ledgers',type=Path)
    cli.add_argument('frames',type=Path)
    cli.add_argument('work',type=Path)
    a=cli.parse_args()
    run(a.ledgers.resolve(),a.frames.resolve(),a.work.resolve())
