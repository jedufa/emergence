"""Isolate the mutation that prevented forgetting after a third gain."""
from argparse import ArgumentParser
import csv
import json
from . import ancestry, equivalent, benefit as b
from .. import assay as a, report as r

HERE=b.q.g.HERE


def tables():
    s=json.loads((HERE/'ancestry-12000095.json').read_text())
    old,active,last=s['ancestry']['versions'][-3:]
    a.check(ancestry.flip(old['code'],64)==active['code'] and
            ancestry.flip(active['code'],105)==last['code'],'actual changes')
    a.check(active['edit']['state']==2 and active['edit']['before']==0
            and active['edit']['after']==2,'edit')
    altered=ancestry.flip(last['code'],64)
    for left,right in ((old['code'],altered),(active['code'],last['code'])):
        a.check(equivalent.canonical(left,0)==equivalent.canonical(right,0),'silent change')
    return dict(cycle=old['code'],stable=active['code'],actual=last['code'],reverted=altered)


def controlled(t,witness,arm):
    state,e=0,64
    track=[]
    for k,take,symbol in zip(witness['cues'],witness['actions'],witness[arm],strict=True):
        grab,lo,hi=t[state][k+1]
        if grab != take:
            return dict(states=track,energy=e,response='different_action',
                        first_difference=len(track)+1,actual=grab,expected=take)
        a.check(take==(symbol!='.'),'outcome')
        e+=dict(G=9,L=-10).get(symbol,-1)
        state=hi if symbol=='G' else lo
        track.append(state)
    return dict(states=track,energy=e,response=a.fork(t,state,0,e))


def natural(t,event,rows):
    tick=event['tick']
    start=tick-event['streak']
    state=rows[start]['state']
    seq=[state]
    for j in range(start,tick+2):
        x=rows[j]
        take,lo,hi=t[state][x['cue']+1]
        if j<=tick:
            a.check(take==x['took']==1,'different action')
            state=hi if x['net']==9 else lo
            seq.append(state)
    return dict(states=seq,decision=take,net=(9 if x['paid']==x['cue'] else -10) if take else -1)


def report():
    codes=tables()
    s=json.loads((HERE/'ancestry-12000095.json').read_text())['controlled']
    life=json.loads((HERE/'lives.json').read_text())['12000095']
    with (HERE/'life-12000095.csv').open() as f:
        rows={int(x['tick']):{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)}
    variants={}
    for name in ('actual','reverted'):
        t=a.archive.machine(codes[name],True)
        variants[name]=dict(code=codes[name],ladder=a.ladder(t,0,False),
            controlled={k:controlled(t,s,k) for k in ('strong','weak')},
            natural={k:natural(t,v,rows) for k,v in life['example'].items()})
    for k,case in life['example'].items():
        a.check(variants['actual']['natural'][k]['net']==case['net'],'natural response')
    scores={}
    for arm,(h,e) in b.REGIMES.items():
        score=b.paired(codes['actual'],{k:codes[k] for k in ('cycle','stable','reverted')},
                       a.tapes(49160512,4096,hazard=h,error=e))
        a.check(score['against']['stable']['ties']==4096 and
                score['against']['cycle']==score['against']['reverted'],'silent replay')
        scores[arm]=score
    return dict(variants=variants,scores=scores)


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    out=report()
    r.save(HERE/'stability.json',out,args.write)
    for k,v in out['scores'].items():
        print(k,v['against']['cycle'],flush=True)
