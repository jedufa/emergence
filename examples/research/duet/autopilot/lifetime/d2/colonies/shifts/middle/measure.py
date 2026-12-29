"""Evaluate every endpoint draw under two out-of-sample EIMF protocols."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from .generate import HERE, START, END, CASES
from .. import census as c
from ..census import check
from ..theory import exact

FIXED=(0,1,3,7,6,4)
KEYS='first second third edges net survived seen took harmful'.split()
OFFERS=HERE/'offers.txt'


def panels(path=OFFERS):
    packets=defaultdict(list)
    for line in path.read_text().splitlines():
        task,rep,pos,t,phase,cue,target,good,decoy=map(int,line.split())
        r=packets[task,rep,pos]
        check(t==len(r) and phase in (0,1,2) and cue in (-1,0,1)
              and {target,good,decoy}<={0,1},'invalid offer')
        truth=pos^(phase%2)
        check(target==(truth if cue==0 else int(cue==1)) and (cue or good==target),'payoff')
        r.append((phase,cue,target,good,decoy))
    result={1:[],2:[]}
    for task in (1,2):
        for rep in range(64):
            pairs=[]
            for pos in (0,1):
                life=packets[task,rep,pos]
                sizes=[sum(e[0]==j for e in life) for j in range(3)]
                check(sizes[0]!=sizes[1] and set(sizes)<={16,24,32,40} and sizes[2]==16
                      and [e[0] for e in life]==sorted(e[0] for e in life),'phase')
                for i in range(0,len(life),8):
                    group=life[i:i+8]
                    counts=Counter(e[1] for e in group)
                    check(counts[0]==6-2*task and counts[-1]==counts[1]==task+1 and
                          sum(e[2]!=e[3] for e in group)==task-1,'packet')
                pairs.append([(e[0],e[1],e[4]) for e in life])
                result[task].append(life)
            check(pairs[0]==pairs[1],'false mapping not matched')
    check(len(packets)==256,'extra tapes')
    return result


def scalar(v,mask,mode,panel):
    score=dict.fromkeys(KEYS,0)
    for life in panel:
        state,energy=0,64
        for phase,cue,target,good,fake in life:
            take=(v>>(3*state+cue+1))&1
            if take==target:
                score[KEYS[phase] if not cue else 'edges']+=1
            score['seen']+=1
            score['took']+=take
            score['harmful']+=take*(1-good)
            energy+=take*(16*good-9)-1
            if energy<=0:
                break
            rise=bool(take and (fake if mode==1 else good))
            state=0 if mode==2 else exact.destination(v,state,cue,rise)&mask
        score['net']+=energy-64
        score['survived']+=energy>0
    return score


def evaluate(tables,source,path=OFFERS):
    ordered=sorted(tables)
    with tempfile.TemporaryDirectory() as work:
        exe=Path(work)/'measure'
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O3',HERE/'measure.cpp',
                        '-o',exe],check=True)
        raw=subprocess.check_output([exe,path],input=''.join(f'{v} {m}\n' for v,m in ordered).encode())
    data={}
    for line in raw.splitlines():
        v,m,t,*nums=map(int,line.split())
        check((v,m,t) not in data and len(nums)==27,'repeated score')
        arms=[]
        for i in range(3):
            s=dict(zip(KEYS,nums[9*i:9*i+9],strict=True))
            check(0<=s['survived']<=128 and 0<=s['harmful']<=s['took']<=s['seen']
                  and s['net']==7*s['took']-16*s['harmful']-s['seen'],'payment')
            arms.append(s)
        data[v,m,t]=arms
    check(set(data)=={(v,m,t) for v,m in ordered for t in (1,2)},'coverage')
    for v,m in ordered[::max(1,len(ordered)//12)]:
        for t in (1,2):
            for mode in range(3):
                check(scalar(v,m,mode,source[t])==data[v,m,t][mode],'scalar audit')
    return data,raw


def like_best(v,mask,start):
    todo=[(0,start)]
    seen=set()
    while todo:
        i,j=todo.pop()
        if (i,j) in seen:
            continue
        seen.add((i,j))
        for cue in (-1,0,1):
            take=(v>>(3*i+1+cue))&1
            if take!=int(cue>0 or (not cue and j)):
                return False
            for rise in range(1+take):
                updated=int(cue>0) if take and not rise else j
                todo.append((exact.destination(v,i,cue,rise)&mask,updated))
    return True


def denominators(panel):
    total=dict.fromkeys(KEYS[:4],0)
    for life in panel:
        for phase,cue,*_ in life:
            total[KEYS[phase] if not cue else 'edges']+=1
    return total


def classify(arms,rivals,total):
    full=arms[0]
    controls=arms[1:]+rivals
    margins=[full[k]-max(r[k] for r in controls) for k in ('second','third')]
    edge=10*full['edges']>=9*total['edges']
    net=full['net']>max(r['net'] for r in controls)
    middle=all(10*m>=total[k] for k,m in zip(('second','third'),margins))
    return middle,edge,net


def report(folder,save=None,ids=range(START,END)):
    rows,h=c.read(folder,ids,CASES)
    source=panels()
    final={key:[rows[(i,)+key+(65536,)] for i in ids] for key in CASES}
    tables={(r['draw'],3 if k[1] else 1) for k,group in final.items() for r in group if r['live']}
    scores,raw=evaluate(tables|{(v,1) for v in FIXED},source)
    if save:
        with save.open('xb') as f:
            f.write(raw)
    total={t:denominators(p) for t,p in source.items()}
    rivals={t:[scores[v,1,t][0] for v in FIXED] for t in source}
    arms={}
    for (task,mode),group in final.items():
        name=f'{task}_{mode}'
        mask=3 if mode else 1
        counts={k:sum(r[k] for r in group) for k in (*c.COUNTS,'live')}
        sampled={r['id']:r['draw'] for r in group if r['live']}
        arm=arms[name]=dict(occupied=len(sampled),counts=counts)
        if task==2:
            related={}
            for r in group:
                hits={v for v in r['hist'] if any(like_best(v,mask,s) for s in (0,1))}
                if hits:
                    related[r['id']]=[sum(r['hist'][v] for v in hits),int(r['draw'] in hits)]
            arm['matches']=related
        both=set(sampled)
        for t in (1,2):
            wins=[]
            flags=Counter()
            summary=[Counter() for _ in range(3)]
            top=0
            for i,v in sampled.items():
                values=scores[v,mask,t]
                okay=classify(values,rivals[t],total[t])
                flags[''.join(str(int(x)) for x in okay)]+=1
                top=max(top,values[0]['net'])
                for agg,s in zip(summary,values):
                    agg.update(s)
                if all(okay):
                    wins.append(i)
            arm[str(t)]=dict(qualified=wins,gates=dict(flags),totals=summary,peak_net=top)
            both.intersection_update(wins)
        arm['both']=sorted(both)
    contrasts={}
    for t in (1,2):
        active,masked=(arms[f'{t}_{m}'][str(t)]['qualified'] for m in (1,0))
        contrasts[t]=c.compare(set(active),set(masked),len(ids))
    return dict(assigned=len(ids),ledger=h,offers=sha256(OFFERS.read_bytes()).hexdigest(),
                scores=sha256(raw).hexdigest(),tables=len(tables),denominators=total,
                fixed=rivals,groups=arms,contrasts=contrasts)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?',default=HERE/'ledger')
    p.add_argument('--save',type=Path)
    x=p.parse_args()
    print(json.dumps(report(x.folder,x.save),indent=2,sort_keys=True))
