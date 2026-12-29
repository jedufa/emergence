"""Reproduce the earliest different winner without reinjecting a changed action."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from . import run as r

ARMS = ("replace", "up", "down", "sham")
END = {-1:"converged", -2:"censored", -3:"identical"}
HERE = Path(__file__).resolve().parent


def inputs(data):
    for uid,(pair,trace) in data.items():
        yield f"{uid} {len(trace)} {pair[0]} {pair[1]}\n"
        for a,x,base in trace:
            yield ' '.join(map(str,[a,x,*base]))+'\n'


def execute(data, work, mode):
    binary = work / mode
    flags = ['-O2'] if mode=='fast' else ['-O1','-D_GLIBCXX_ASSERTIONS','-fsanitize=undefined',
                                         '-fno-sanitize-recover=all']
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror',*flags,
                    str(HERE/'first.cpp'),'-o',str(binary)],check=True)
    return subprocess.run([str(binary)],input=''.join(inputs(data)).encode(),
                          stdout=subprocess.PIPE,check=True).stdout


def replay(pair, trace, states, actual, i, arm):
    """Double-check the entire fork including the clamped diagonal control."""
    rows = r.decode(pair)
    old = trace[i][1]
    new = (trace[i+1][1], old+1, max(1,old-1), old)[arm]
    if new == old:
        return (-3,-1,0,-1,-1)
    h = r.update(rows, states[i], new)
    clamp = h
    first = joined = -1
    for t in range(i+1, len(trace)):
        gap = t-i-1
        if h == states[t]:
            return (-1,-1,0,-1,-1)
        _,energy,base = trace[t]
        if clamp==states[t] and joined==-1:
            joined = gap
        if r.score(rows, clamp, base)[1] != actual[t][1] and first==-1:
            first = gap
        _,win,unique = r.score(rows,h,base)
        if win != actual[t][1]:
            strict = int(unique and actual[t][2])
            if strict and gap >= 6:
                r.check(clamp==states[t] and 0 <= joined <= 6, "clamp convergence")
                return (gap,win,strict,first,joined)
            return (gap,win,strict,-1,-1)
        clamp = tuple(max(-1023,min(1023,sense*energy+sum(
            w*(states[t][j] if j==row else clamp[j]) for j,w in links)))
            for row,(sense,links,_) in enumerate(rows))
        h = r.update(rows,h,energy)
    return (-2,-1,0,-1,-1)


def generate():
    data = {uid:(pair,trace) for uid,pair,trace in r.histories()}
    with tempfile.TemporaryDirectory() as work:
        raw = execute(data, Path(work), "fast")
        r.check(raw == execute(data,Path(work),"checked"),"build disagreement")
    lines = iter(raw.splitlines())
    counts = {k:Counter() for k in ARMS}
    gaps = {k:Counter() for k in ARMS}
    delayed, known = [], []
    checked = 0
    for uid,(pair,trace) in data.items():
        _,states,actual = r.path(pair,trace)
        for i in range(len(trace)-1):
            for arm,k in enumerate(ARMS):
                if arm == 0 and i+2 >= len(trace):
                    continue
                who,position,code,gap,win,strict,early,joined = map(int,next(lines).split())
                r.check((uid,i+1,arm)==(who,position,code),"wrong trial")
                c = counts[k]
                c['assigned'] += 1
                saved = uid==216255 and i+1==276-17 and arm==0
                if saved or gap>=6 or (uid*13+i*19+arm)%103==0:
                    expected = replay(pair,trace,states,actual,i,arm)
                    r.check((gap,win,strict,early,joined)==expected,"sparse disagreement")
                    checked += 1
                if saved:
                    known.append(dict(uid=uid,edit=i+1,gap=gap,first=i+gap+2 if gap>=0 else None))
                if gap<0:
                    c[END[gap]]+=1
                else:
                    gaps[k][gap]+=1
                    c["diverged"]+=1
                    c["strict"]+=strict
                    if gap>=6 and strict:
                        c["delayed_strict"]+=1
                        t=i+gap+1
                        delayed.append(dict(uid=uid,edit=i+1,probe=k,choice=t+1,gap=gap,
                                            actual=trace[t][0],alternative=win,
                                            clamp_first_gap=early,clamp_join_gap=joined))
    r.check(next(lines,None) is None and len(known)==1, "record coverage")
    for k,c in counts.items():
        r.check(c['assigned']==sum(c[key] for key in (*END.values(),'diverged')), "partition")
        c["delayed_people"]=len({x['uid'] for x in delayed if x['probe']==k})
    return dict(counts=counts,gaps={k:dict(sorted(v.items())) for k,v in gaps.items()},
                delayed=delayed,known=known[0],checked=checked,
                native_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    print(json.dumps(generate(),indent=2,sort_keys=True))
