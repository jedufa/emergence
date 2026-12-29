"""Common voluntary test tapes with the same signed offers at each gap length."""
from functools import lru_cache
from itertools import product
from math import ceil
from random import Random

from .observe import LENGTHS,machine,payment,check

N=128
REPEATS=4096


def tapes(pool):
    rng=Random(9217050000+pool)
    panel=[]
    for _ in range(N):
        tape=[]
        for j in range(64):
            cue=rng.choice((-1,1))
            roll=rng.randrange(16) if j<63 and not rng.randrange(5) else -1
            tape.append((cue,roll))
        panel.append(tape)
    return panel


def life(table,tape,length,sign,mode):
    state,energy,hits=0,64,0
    returning=False
    for cue,roll in tape:
        eat,low,high=table[state][cue+1]
        hits+=returning and eat==(cue==sign)
        net=payment(eat,cue,sign)
        energy+=net
        if energy<=0:
            break
        state=high if net>0 else low
        returning=roll>=0
        if not returning:
            continue
        for _ in range(length):
            eat,state,_=table[state][1]
            energy+=payment(eat,0,sign)
            if energy<=0:
                return energy-64,1,hits
        mode^=roll==0
        if mode:
            sign=-sign
    return energy-64,int(energy<=0),hits


def quartet(table,tape,length):
    data=[life(table,tape,length,s,m) for s,m in product((-1,1),(0,1))]
    return tuple(map(sum,zip(*data,strict=True)))


def assessor(pool):
    rng=Random(97145241+pool)
    panel=tapes(pool)
    indices=[rng.choices(range(N),k=N) for _ in range(REPEATS)]
    scheduled=tuple(4*sum(r>=0 for _,r in tape) for tape in panel)

    @lru_cache(maxsize=256)
    def resample(values):
        return [sum(map(values.__getitem__,idx)) for idx in indices]

    def interval(values,bases):
        estimates=sorted(x/y for x,y in zip(resample(values),resample(bases),strict=True))
        return [round(x,6) for x in (sum(values)/sum(bases),estimates[ceil(.025*REPEATS)-1],
                                     estimates[ceil(.975*REPEATS)-1])]

    def assess(entry):
        rows=[]
        for length in LENGTHS:
            pair={}
            row=dict(pool=pool,id=entry.id,length=length,lives=4*N,returns=sum(scheduled))
            for arm,code in [('child',entry.child),('parent',entry.original)]:
                table=machine(code)
                values=[quartet(table,tape,length) for tape in panel]
                for key,col in zip(('net','deaths','hits'),zip(*values,strict=True),strict=True):
                    pair[arm,key]=col
                    row[f'{arm}_{key}']=sum(col)
                check(row[f'{arm}_hits']<=row['returns'],'return count')
            for key,metric in [('net','energy'),('deaths','mortality'),('hits','accuracy')]:
                values=tuple(x-y for x,y in zip(pair['child',key],pair['parent',key],strict=True))
                bases=scheduled if key=='hits' else (4,)*N
                point,low,high=interval(values,bases)
                row[metric]=point
                row[metric+'_low']=low
                row[metric+'_high']=high
            rows.append(row)
        return rows
    return assess
