"""Specificity of transfer beyond all familiar pause lengths."""
import json
from pathlib import Path
from random import Random
from .report import IDS, HERE, c, a, r, g, check

SEEDS=(52419041,52419051)
GROUPS={'multiples':(6,6,9,9),'others':(7,7,8,8),'uniform':(6,7,8,9)}


def grid(seed):
    cues,order=Random(seed),Random(seed+100)
    panels=[[] for _ in GROUPS]
    for _ in range(16):
        offers=[cues.choice((-1,1)) for _ in range(198)]
        ids=sum((order.sample(range(4),4) for _ in range(12)),[])
        for panel,four in zip(panels,GROUPS.values(),strict=True):
            for sign,mode in a.s.t.POLARITIES:
                tape=[(cue,int(cue==sign),0) for cue in offers[:6]]
                for i,k in enumerate(ids):
                    tape.extend([(0,0,0)]*four[k])
                    mode^=int(i in (16,32))
                    if mode:
                        sign=-sign
                    tape.extend((q,int(q==sign),int(j==0)) for j,q
                                in enumerate(offers[6+4*i:10+4*i]))
                check(len(tape)==558,'bad length')
                panel.append(tape)
    return panels


def compare(x,y):
    return dict(original=sum(x),coverage=sum(y),
                change=a.d.diff([j-i for i,j in zip(x,y,strict=True)]))


def report():
    tests=sum((grid(seed) for seed in SEEDS),[])
    data=[]
    for folder,pools,cases in ((Path(r.__file__).parent,r.IDS,g.CASES),
                               (HERE,IDS,((0,1),))):
        _,ends,ledger=a.d.read(folder/'ledger',pools,cases,g.CUTS)
        live=[(i,1,row['draw']) for i in IDS
              if (row:=ends[i,0,1,g.CUTS[-1]])['live']]
        stats,inputs,digest=c.score(live,tests)
        data.append((stats,dict(ledger=ledger,inputs=inputs,scores=digest)))
    check(data[0][0].keys()==data[1][0].keys(),'missing pair')
    output={}
    for cohort,blocks in ((str(SEEDS[0]),[0]),(str(SEEDS[1]),[3]),('combined',[0,3])):
        series={}
        hits=[]
        for j,key in enumerate(GROUPS):
            series[key]={}
            for metric in ('correct','survival','returns','energy'):
                arrays=[[sum(stats.get((i,1),{}).get(metric+str(offset+j),0)
                             for offset in blocks) for i in IDS] for stats,_ in data]
                series[key][metric]=compare(*arrays)
                if metric=='correct':
                    hits.append(arrays)
        contrasts=[[v-w for v,w in zip(x,y,strict=True)] for x,y
                   in zip(hits[0],hits[1],strict=True)]
        series['multiples_minus_others']=compare(*contrasts)
        output[cohort]=series
    return dict(assigned=len(IDS),present=len(data[0][0]),scored_per_test=len(IDS)*3072,
                sources=[receipt for _,receipt in data],assays=output)


if __name__=='__main__':
    print(json.dumps(report(),indent=2,sort_keys=True))
