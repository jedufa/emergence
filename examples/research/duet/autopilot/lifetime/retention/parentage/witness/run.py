"""Recount a selected historical decision. Return only aggregate findings and hashes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from . import controller as c, family, sensors
from .native import CHOICE, EDIT, HERE, TICK, UID, check, digest, r, validate_work


def prior():
    with (HERE.parent/'parents.csv').open() as stream:
        selected, = ({k:int(v) for k,v in x.items()} for x in csv.DictReader(stream)
                     if (int(x['seed']),int(x['uid']),int(x['tick']))==(r.source.SEED,UID,TICK))
    check((selected['choice'],selected['start'],selected['delay'])==(CHOICE,EDIT,CHOICE-EDIT-1),
          'selected case')
    return selected


def mechanism(trace,stale,shift):
    """Check fourth-row retention and fifth-row clipping without exporting a trajectory."""
    actual = [s.h for s in trace]
    loss = same = longest = real_clips = other_clips = 0
    for t in range(EDIT,CHOICE):
        n = t-EDIT
        left,right = actual[t],stale[t]
        fourth = right[3]-left[3]
        fifth = right[4]-left[4]
        expected = 0 if n<2 else shift if n==2 else 2*(-1)**n*shift
        check(fourth==expected,'fourth feedback')
        u,v = [-sum(seq[t-1][2:5]) for seq in (actual,stale)]
        check((c.clip(u),c.clip(v))==(left[4],right[4]), 'fifth bounds')
        loss += (-1)**n*((v-c.clip(v))-(u-c.clip(u)))
        ideal = shift*(2*n-1) if n else 0
        check((-1)**n*fifth==ideal-loss,'fifth feedback')
        real_clips += u!=left[4]
        other_clips += v!=right[4]
        same = same+1 if left[4]==right[4] and abs(left[4])==1023 else 0
        longest = max(longest,same)
    return dict(recorded_clips=real_clips,repeat_clips=other_clips,
                longest_equal_at_limit=longest,fourth_difference=abs(2*shift))


def exchange(pair,a,b,base):
    """Move just the fifth rest contribution in either direction."""
    old,new = c.score(pair,a,base),c.score(pair,b,base)
    coefficient = r.decode(pair)[4][2][0]
    v,w = (96*r.sign(x[4])*coefficient for x in (a,b))
    def move(xs,delta):
        return (xs[0]+delta,*xs[1:])
    removed = move(old,-v)
    check(move(old,w-v)==new and move(new,v-w)==old and move(new,-w)==removed,
          'single score exchange')
    check(c.best(old)[0]==c.best(removed)[0] and c.best(removed)[1]>0, 'removal control')
    return dict(reciprocal=True,removal_changes_winner=False)


def restorations(pair,trace,path,delta):
    counts = Counter()
    for common in (1,6,24):
        t = EDIT+common
        changed = tuple(i for i in range(6) if trace[t].h[i]!=path[t][i])
        for rows in [(k,) for k in changed]+[changed]:
            result,states,_ = c.replay(pair,trace,EDIT,delta,t,rows)
            check(states[:t]==path[:t] and all(states[t][k]==trace[t].h[k] for k in rows),
                  'restoration placement')
            if rows==changed:
                check(states==path[:t]+[s.h for s in trace[t:]],'restored suffix')
            elif common in (6,24):
                check(result['status']==('same' if rows==(3,) else 'hit'),'feedback restoration')
            counts[result['status']] += 1
    return dict(counts)


def generate(work):
    work = validate_work(work)
    data = c.archive()
    pair = c.recover(data)
    trace = c.read(work,pair)
    previous = prior()
    delta = trace[EDIT-2].reading-trace[EDIT-1].reading
    main,path,_ = c.replay(pair,trace,EDIT,delta)
    check(main['status']=='hit' and previous['ordinary']==trace[EDIT-1].reading and
          previous['stale']==trace[EDIT-2].reading, 'absent effect or wrong probe')
    for key,value in [('act',main['act']),('alt',main['alternative']),('lead',main['lead']),
                      ('gap',main['gap']),('fifth',1),('width',len(path[-1]))]:
        check(previous[key]==value,'parent record '+key)

    differences = 0
    for choice,(s,h) in enumerate(zip(trace,path,strict=True),1):
        alternate = c.score(pair,h,s.base)
        check(min(c.best(alternate)[1],c.best(s.scores)[1])>0 and
              (s.action!=c.best(alternate)[0])==(choice==CHOICE),'winner or tie')
        differences += s.scores!=alternate
    shifts = Counter()
    units = Counter()
    for difference in range(-16,17):
        out,states,_ = c.replay(pair,trace,EDIT,difference)
        if not difference:
            check(states==[s.h for s in trace] and not out['first_scores'],'sham')
        if abs(difference)==1:
            units[out['status']] += 1
        shifts[out['status']] += 1
    adjacent = Counter()
    for j in range(2,CHOICE):
        diff = trace[j-2].reading-trace[j-1].reading
        if not diff:
            continue
        out,states,_ = c.replay(pair,trace,j,diff)
        adjacent[out['status']] += 1
        if out['status']=='hit' and j!=EDIT:
            joined = next(t for t in range(j,CHOICE) if states[t]==path[t])
            check(states[joined:]==path[joined:], 'coalescence')
    check(adjacent['hit']==previous['probes'],'matching starts')
    return dict(protocol='duet.parentage.witness.aggregate.v1',
                plan_sha256=digest((HERE/'PLAN.md').read_bytes()),
                evidence_sha256=digest((work/'native.json').read_bytes()),
                archive_sha256=digest(r.source.SOURCE.read_bytes()),
                unique_decisions=len(trace), common_updates=CHOICE-EDIT-1,
                changed_scores=differences, feedback=mechanism(trace,path,delta),
                exchange=exchange(pair,trace[-1].h,path[-1],trace[-1].base),
                restorations=restorations(pair,trace,path,delta),
                shifts=dict(shifts), unit_shifts=dict(units), adjacent=dict(adjacent),
                settlement=family.analyze(work,data,trace,previous),
                ordinary=sensors.analyze(work,pair,trace))


def verify(work):
    result = generate(work)
    check(json.loads((HERE/'summary.json').read_bytes())==result,'aggregate drift')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True,help='private observer output directory')
    verify(cli.parse_args().work)
    print('Verified the aggregate findings against both private historical observations')
