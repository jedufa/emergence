"""Extract a real EIMF measurement from an evolved draw in a different experiment."""
from ..middle import measure as m
from ..middle.jitter.study import EXAMPLE, matches
from ..census import check


def example():
    i=10000094
    lines=(m.HERE/'ledger'/f'{i-i%4}.txt').read_text().splitlines()
    line,=[v for v in lines if v.startswith(f'{i} 1 2 65536 ')]
    row=m.c.decode(line)
    code=row['draw']
    check(code==EXAMPLE and matches(code,3),'sample does not match')
    life=m.panels()[1][0]
    state=0
    energy=64
    steps=[]
    for tick,(phase,cue,target,good,_) in enumerate(life):
        take=(code>>(3*state+1+cue))&1
        delta=take*(7 if good else -9)-1
        energy+=delta
        after=m.exact.destination(code,state,cue,delta>0)
        check(energy>0 and target==good,'example assignment')
        steps.append(dict(tick=tick,phase=phase,cue=cue,good=good,take=take,delta=delta,
                          energy=energy,state=state,after=after))
        state=after
    return dict(pool=i,genome=str(code),steps=steps)
