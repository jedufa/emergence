"""Post hoc check of the T2 extreme cue pathway on the same recorded offers."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

from . import audit, run
from .audit import require

OFF=((4,0x10),(6,0x39))
ON=((6,0x04),(4,0x25))
DISABLED=((4,0),(6,0x39))


def packet_types(pays):
    """Enumerate all distinguishable T2 packets including the exceptional item."""
    slots=set(range(8))
    side=1 if pays else -1
    for middle in combinations(range(8),2):
        for same in combinations(sorted(slots-set(middle)),3):
            for exception in same:
                packet=[]
                for i in range(8):
                    cue=0 if i in middle else (side if i in same else -side)
                    target=pays if not cue else int(cue==1)
                    packet.append((cue,target,target^int(i==exception)))
                yield packet


def before_signal(packet):
    signal=next(j for j,(cue,_,good) in enumerate(packet) if cue==1 and not good)
    return sum(cue==0 for cue,_,_ in packet[:signal])


def decision(state,cue,good):
    """Semantic rule with no lookup bits. Good enters only after a gather."""
    if cue<0:
        return 0,state
    if cue>0:
        return 1,state if good else 1
    if not state:
        return 0,0
    return 1,int(good)


def packet_proof():
    # Verify both starts and every legal one-step transition, then the
    # state, mistakes and energy for every possible unlabeled packet.
    for state in (0,1):
        for cue in (-1,0,1):
            for good in (0,1):
                act,child=decision(state,cue,good)
                for table,swap in ((OFF,0),(ON,1)):
                    take,low,high=audit.expanded(table[state^swap])[1+cue]
                    dest=high if take and good else low
                    require((act,child)==(take,dest^swap),'co-winner disagrees')
    counts=[]
    for pays in (0,1):
        packets=set(map(tuple,packet_types(pays)))
        require(len(packets)==1680,'packet count')
        counts.append(len(packets))
        for packet in packets:
            for start in (0,1):
                state=start
                net=misses=0
                for cue,target,good in packet:
                    action,state=decision(state,cue,good)
                    require(not cue or action==target,'extreme error')
                    misses+=action!=target
                    net+=(6 if good else -10) if action else -1
                want=before_signal(packet)*(1-start) if pays else start
                require(state==pays and misses==want,'packet did not settle')
                require(net==(11-7*misses if pays else 13-9*misses),'packet balance')
    return counts


def play(table,paths):
    """Ordinary scalar replay without the scan's bit or integer arithmetic."""
    totals=dict.fromkeys(audit.FIELDS,0)
    rows=tuple(map(audit.expanded,table))
    for path in paths:
        state,energy=0,64
        for phase,cue,target,good in path:
            take,low,high=rows[state][cue+1]
            totals['ticks']+=1
            totals['meals']+=take
            totals['bad']+=take and not good
            if cue:
                totals['extreme']+=take==target
            else:
                totals['mid'+str(phase)]+=1
                totals['hit'+str(phase)]+=take==target
            energy+=(6 if good else -10) if take else -1
            if energy<=0:
                break
            state=high if take and good else low
        totals['net']+=energy-64
        totals['survived']+=energy>0
    return totals


def report(file=run.OFFERS):
    paths=audit.load(file.read_bytes())[1]
    denominators=run.scheduled(paths)
    positions=[[0]*3 for _ in range(3)]
    for path in paths:
        for i in range(0,len(path),8):
            phase=path[i][0]
            if i and phase==path[i-1][0]:
                continue
            packet=[(c,t,g) for _,c,t,g in path[i:i+8]]
            if any(not c and target for c,target,_ in packet):
                positions[phase][before_signal(packet)]+=1
    require(all(sum(row)==64 for row in positions),'phase coverage')
    late=[row[1]+2*row[2] for row in positions]
    outcomes={run.name(k):play(k,paths) for k in (OFF,ON,DISABLED)}
    for table in (OFF,ON,DISABLED):
        actual=outcomes[run.name(table)]
        require(actual['survived']==128 and actual['extreme']==denominators['extreme'],
                'unexpected death or extreme choice')
        middle=denominators['middle']
        pairs=sum(middle)//4
        if table==DISABLED:
            misses=[n//2 for n in middle]
            energy=10*pairs
        else:
            harmful=[64*int(table==ON),64,64]
            skipped=[late[0]*int(table==OFF),*late[1:]]
            misses=[a+b for a,b in zip(skipped,harmful,strict=True)]
            energy=24*pairs-9*sum(harmful)-7*sum(skipped)
        require(energy==actual['net'],'energy attribution')
        require(misses==[n-actual['hit'+str(k)] for k,n in enumerate(middle)],'miss attribution')
    return dict(distinct_packets=packet_proof(),middle_before_bad_positive=positions,
                total_before=late,scores=outcomes)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--offers',type=Path,default=run.OFFERS)
    print(json.dumps(report(parser.parse_args().offers),indent=2,sort_keys=True))
