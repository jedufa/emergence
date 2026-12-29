"""Recompute all ordinary scores directly from physical policy alleles and observations."""
from .native import CHOICE, UID, TICK, check, r


def clamp(i):
    return min(127,max(-127,i))


def midpoint(a,b):
    v = a+b
    return (abs(v)//2)*r.sign(v)


def analyze(work,pair,trace):
    rows = (work/'sensors.txt').read_bytes().splitlines()
    def read(index,tag):
        actual,*raw = rows[index].split()
        check(actual==tag,'policy input tag')
        return tuple(map(int,raw))
    check(len(rows)==CHOICE+3,'sensor count')
    a,*x = read(0,b'A')
    b,*y = read(1,b'A')
    check((a,b)==(0,1) and len(x)==len(y)==112,'policy strands')
    # The historical tracker masks feature 14 (absolute time parity)
    # in the expressed policy after birth.
    weights = tuple(0 if i//7==14 else midpoint(u,v) for i,(u,v) in enumerate(zip(x,y,strict=True)))
    check(weights==read(2,b'W'),'expressed policy')
    def dot(xs):
        return tuple(sum(value*weights[7*i+j] for i,value in enumerate(xs)) for j in range(7))
    last = 30
    charged = compensated = 0
    for j,step in enumerate(trace,1):
        (tick,age,site,before,fee,energy,health,stock,damage,jungle,impact,pending,scent,
         waste,north,east,terrain,*xs) = read(j+2,b'S')
        check(tick==TICK-CHOICE+j and age==j-1 and before==last and fee in (0,1)
              and energy==before-fee and min(energy,health)>0,'physical clock or debit')
        packed = tuple(map(clamp,(
            32,energy//8-16,health//4-16,stock//4-16,8*damage-16,jungle-16,impact//4-16,
            pending//4-16,scent//4-16,waste//4-16,age//8-16,32*north-16,32*east-16,
            32*(UID%2)-16,32*((tick-1)%2)-16,stock-impact-terrain*8)))
        check(packed==tuple(xs[:16]),'ordinary inputs')
        original = (packed[0],clamp(before//8-16),*packed[2:])
        check(dot(original)==step.base,'ordinary score reconstruction')
        vote = r.score(r.decode(pair),step.h,[0]*7)[0]
        expected = tuple(v+weights[7+i]*(original[1]-packed[1]) for i,v in enumerate(vote))
        check(expected==tuple(xs[16:]) and
              tuple(v+k for v,k in zip(expected,dot(packed),strict=True))==step.scores,
              'energy adjustment or total')
        last = step.reading
        charged += fee
        compensated += int(original!=packed)
    return dict(observed=CHOICE,raw_inputs=CHOICE*16,computed=CHOICE*7,charges=charged,
                corrections=compensated)
