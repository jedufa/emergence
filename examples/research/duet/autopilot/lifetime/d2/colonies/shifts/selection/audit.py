"""Independently replay one matched mixed-population tape in Python."""
import subprocess

from ..theory import exact
from ..theory.rules import check
from .run import chunks


def simulate(colony,slot,genome,q,tape):
    # Resident identity is given by birth index. Background is zero,
    # focal is one, and family descendants carry increasing positive IDs.
    pop = [[*r,0] for r in colony]
    pop[slot][0] = genome
    pop[slot][-1] = 1
    births,death,removed,turns,member = 0,0,0,0,1
    for step in tape:
        waiting,free = [],[]
        for j,(cell,event) in enumerate(zip(pop,step,strict=True)):
            g,sign,rule,state,energy,gap,ident = cell
            if energy<=0:
                free.append(j)
                continue
            raw,cue,roll,edit,private,mode,pause = event
            turns += ident==1
            if gap:
                cue,pause = 0,0
                rule ^= roll < (q if ident==1 else 1)
                sign *= 1-2*rule
            eat = (g>>(3*state+1+cue))&1
            increment = -1-eat+eat*(8 if cue==sign else -8)
            energy += increment
            if energy<=0:
                free.append(j)
                death += ident==1
                ident = 0
            else:
                state = exact.destination(g,state,cue,increment>0)
                if energy>=128:
                    births += ident==1
                    energy -= 64
                    child = g
                    if edit>=0:
                        candidate = g^(1<<edit)
                        if all((candidate>>b)&7 not in (2,5) for b in range(0,12,3)):
                            child = candidate
                    member += ident!=0
                    newborn = [child,private,mode,0,64,0,member if ident else 0]
                    waiting.append((raw,newborn))
            pop[j] = [g,sign,rule,state,energy,pause,ident]
        for raw,baby in waiting:
            if free:
                check(raw >= (1<<64)%len(free),'rejection requires reserve')
                pos = raw%len(free)
                dest = free[pos]
                free[pos] = free[-1]
                free.pop()
            else:
                dest = raw%len(pop)
                removed += pop[dest][-1]==1
            pop[dest] = baby
    return [births,death,removed,int(pop[slot][-1]==1),sum(x[-1]!=0 for x in pop),turns]


def check_tape(work,batches):
    """First placed entrant in processing order, observed start, rates 1 and 8."""
    for ids in chunks(batches):
        groups = (work/f'capture-{ids[0]}.txt').read_bytes().splitlines()
        for j,i in enumerate(ids):
            info = list(map(int,groups[5*j+3].split()))
            slot,sign,mode,parent,entrant = info[4:9]
            if slot<0:
                continue
            data = list(map(int,groups[5*j+4].split()))
            colony = [data[k:k+6] for k in range(0,len(data),6)]
            raw = subprocess.check_output([work/'contest','--inputs',str(i),'0'])
            draws = [list(map(int,s.split())) for s in raw.splitlines()]
            check(len(draws)==128*256,'audit tape length')
            tape = [draws[k:k+256] for k in range(0,len(draws),256)]
            text = (work/f'contest-{ids[0]}.txt').read_text().splitlines()
            rows = [list(map(int,s.split())) for s in text]
            start = 2*mode+int(sign==1)
            for q in (1,8):
                actual = next(row[4:] for row in rows if row[:4]==[i,0,start,q])
                expected = [v for g in (entrant,parent) for v in simulate(colony,slot,g,q,tape)]
                check(actual==expected, 'independent continuation mismatch')
            return i
    return None
