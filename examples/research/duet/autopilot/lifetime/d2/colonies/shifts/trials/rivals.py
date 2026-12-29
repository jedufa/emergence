"""Fixed rivals and independently interpretable adaptive competitors."""
from ..census import check
from ..archive import probe as p


def evolved(g,active=True):
    # All rows are emitted for the C++ driver, including unreachable ones.
    mask=3 if active else 1
    table=tuple(tuple(((g>>k)&1,(g>>(12+4*k))&mask,(g>>(14+4*k))&mask)
                      for k in range(s*3,s*3+3)) for s in range(4))
    for u,v in zip(p.program(g,active),table,strict=True):
        if u:
            for j,((eat,bad,good),(e,l,h)) in enumerate(zip(u,v,strict=True)):
                check((e,l)==(eat,bad) and (not e or h==good or j==1),'decode')
    return table


def competitor(rule,start=0):
    def row(s,cue):
        a=s^start
        if rule=='take':
            return (int(bool(cue)),0,0)
        if not cue:
            if rule=='odd':
                a^=4^((a>>1)&1)
            elif rule=='update':
                a^=(a>>1)&1
            elif rule=='flip':
                a^=1
            elif rule=='reset0':
                a=0
            elif rule=='reset1':
                a=1
            else:
                check(rule in ('hold','coin'),'unknown')
            return 0,a^start,a^start
        if cue!=2*(a&1)-1:
            return 0,s,s
        flip_rule=rule=='update' or (rule=='odd' and a>=4)
        after=a&3
        return 1,after^1^(2 if flip_rule else 0)^start,after^start
    size={'odd':8,'update':4,'take':1}.get(rule,2)
    return tuple(tuple(row(s,c) for c in (-1,0,1)) for s in range(size))


def controls():
    return {f'{r}{i}':competitor(r,i)
            for r in ('hold','flip','reset0','reset1','take','coin','update','odd')
            for i in range(1 if r=='take' else 4 if r in ('update','odd') else 2)}
