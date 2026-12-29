"""Generate exposure and false feedback separately from the controller."""
from random import Random
from itertools import product
from ..census import check

SCHEDULES=('balanced','independent')
TRAIN=80150209
REPEAT=39999149
POLARITIES=tuple(product((-1,1),(0,1)))


def generate(schedule,seed=TRAIN,condition='change'):
    check(schedule in SCHEDULES and condition in ('change','fixed','rapid'),'tape selector')
    salt=seed+SCHEDULES.index(schedule)*1000000
    rng=Random(salt)
    guesses=Random(salt+60000000)
    decoy=Random(salt+90000000)
    assignments=list(range(4))*4
    decoy.shuffle(assignments)
    for rep in range(16):
        lens=[6]+[2+2*rng.randrange(4) for _ in range(48)]
        cues=[]
        for n in lens:
            if schedule=='balanced':
                order=[rng.choice((-1,1)) for _ in range(n//2)]
                cues.append([y for c in order for y in (c,-c)])
            else:
                cues.append([rng.choice((-1,1)) for _ in range(n)])
        toss=[guesses.randrange(2) for _ in range(48)]
        for sign,mode in POLARITIES:
            # One independent decoy per quartet, four of each type per true setting.
            other,fake_mode=POLARITIES[assignments[rep]]
            tape=[]
            for j,block in enumerate(cues):
                k=j-1
                if k>=0:
                    if ((condition=='change' and k in (16,32)) or
                            (condition=='rapid' and k>0)):
                        mode^=1
                        fake_mode^=1
                    tape.append((0,0,0,toss[k],-1))
                    if mode:
                        sign=-sign
                    if fake_mode:
                        other=-other
                for pos,cue in enumerate(block):
                    tape.append((cue,int(cue==sign),int(cue==other),0,k if pos==0 else -1))
            yield tuple(tape)


def check_tapes(tapes):
    check(len(tapes)==64,'lives')
    for j in range(0,64,4):
        quartet=tapes[j:j+4]
        for x in quartet:
            check([k for *_,k in x if k>=0]==list(range(48)),'returns')
            ends=[i for i in range(1,len(x)) if not x[i-1][0] and x[i][0]]
            check(ends==[i for i,z in enumerate(x) if z[-1]>=0] and
                  x[0][0] and x[-1][0], 'gap runs')
        for step in zip(*quartet,strict=True):
            check(len({(q,f,g,k) for q,_,f,g,k in step})==1,'exposures')
            check(sum(x[1] for x in step)==(2 if step[0][0] else 0),'balance')
