"""Finite witness and exact from-birth identity for the T1 sampling optimum."""
from itertools import permutations, product
import json

from .value import orders, require

EXAMPLE=888216714664446246
GOAL=(1,0,0,0,1)


def trace(take,after,start,n):
    """Repeated middle cues, each followed by no rise. Ignore the final edge."""
    i=start
    out=[]
    for _ in range(n):
        out.append(take[i])
        i=after[i]
    return tuple(out)


def runs(size):
    """Search all middle actions and no-rise edges including all run starts.

    Birth is physical state 0. The very first cue can be middle, so birth
    must gather there. The run can start in any state after four extremes.
    """
    for others in product((0,1),repeat=size-1):
        take=(1,*others)
        for after in product(range(size),repeat=size):
            for i in range(size):
                if trace(take,after,i,5)==GOAL:
                    yield take,after,i


def inserted(take,after):
    """All possible transition maps for one extreme on its actual outcome."""
    for edge in product(range(4),repeat=4):
        # The first cue can be either extreme followed by a middle.
        if not take[edge[0]]:
            continue
        # Put the other three extremes first. They preserve the unique
        # gather state by the preceding observation. Insert the remaining
        # extreme after k harmful-packet middles, then the rest of the
        # middles with no pause through the first cue of the next packet.
        state=0
        for k in (1,2,3):
            state=after[state]
            if trace(take,after,edge[state],5-k)!=(0,)*(4-k)+(1,):
                break
        else:
            yield edge


def certificate():
    possibilities=[list(runs(n)) for n in range(1,5)]
    require(list(map(len,possibilities))==[0,0,0,6],'run witness')
    loops=[tuple(range(4))]
    orders=[]
    for take,after,i in possibilities[-1]:
        require(take==(1,0,0,0) and i==0,'unique gather state')
        # A paid middle can be immediately followed by another middle.
        require([j for j in range(4) if take[j]]==[0],'successful transition')
        require(list(inserted(take,after))==loops,'extreme transition')
        state=[0]
        for _ in range(3):
            state.append(after[state[-1]])
        require(len(set(state))==4 and after[state[-1]]==0,'countdown cycle')
        orders.append(tuple(state))
    return sorted(orders)


def template(labels):
    """Known bits and their fixed values, leaving unreachable edges unconstrained."""
    require(sorted(labels)==list(range(4)),'labels')
    fixed=(1<<12)-1
    value=sum((6 if i==labels[0] else 4)<<(3*i) for i in range(4))
    for k,i in enumerate(labels):
        # Negative rest, middle failure or rest, positive harvest.
        edges=[(-1,0,i),(0,0,labels[(k+1)%4]),(1,1,i)]
        if k==0:
            edges.append((0,1,i))
        for cue,rise,destination in edges:
            offset=12+4*(3*i+cue+1)+2*rise
            fixed|=3<<offset
            value|=destination<<offset
    return fixed,value


def identity(g,classes):
    require(type(g) is int and 0<=g<2**60,'genome format')
    for labels in classes:
        fixed,value=template(labels)
        if g&fixed==value:
            return labels
    return None


def replay(g):
    """Verify every packet from the birth label. Returning there proves induction."""
    exposed=set()
    for food in (False,True):
        for packet in orders():
            state=net=middle=hits=0
            for cue in packet:
                j=3*state+1+cue
                take=(g>>j)&1
                pays=cue>0 or (not cue and food)
                ideal=cue>0 or (not cue and (middle==0 or food))
                require(take==ideal,'wrong action')
                net+=(6 if pays else -10) if take else -1
                middle+=cue==0
                hits+=cue==0 and take==pays
                rise=int(take and pays)
                exposed.add((state,cue,rise))
                state=(g>>(12+4*j+2*rise))&3
            require(state==0 and net==(34 if food else -3) and hits==3+food,'packet reset')
    require(len(exposed)==13,'unexpected observed edge count')
    return exposed


def initial_offset(labels):
    """Check all starting offsets. Any paying packet synchronizes the rule."""
    _,g=template(labels)
    skip=(-labels.index(0))%4
    for food in (False,True):
        for packet in orders():
            state=energy=correct=0
            for cue in packet:
                j=3*state+1+cue
                take=(g>>j)&1
                pays=cue>0 or (not cue and food)
                gain=bool(take and pays)
                energy+=(6 if gain else -10) if take else -1
                correct+=cue==0 and take==pays
                state=(g>>(12+4*j+2*gain))&3
            want=(labels[0],34-7*skip,4-skip) if food else (0,-3,3)
            require((state,energy,correct)==want,'offset behavior')
    return skip


def report():
    classes=certificate()
    encodings=0
    for labels in classes:
        fixed,value=template(labels)
        require(fixed.bit_count()==38 and identity(value,classes)==labels,'mask')
        require(replay(value)==replay(value|(((1<<60)-1)^fixed)),'unused destinations')
        encodings+=1<<(60-fixed.bit_count())
    legal=6**4*4**24
    require(legal%encodings==0,'class ratio')
    example=identity(EXAMPLE,classes)
    require(example is not None,'example mismatch')
    offsets=[initial_offset(x) for x in permutations(range(4))]
    counts=[offsets.count(i) for i in range(4)]
    require(counts==[6]*4,'birth offsets')
    return dict(order_count_by_states=[0,0,0,len(classes)],classes=classes,
                labelings_per_offset=counts,limiting_encodings=4*encodings,
                example=EXAMPLE,example_labels=example,observable_edges=len(replay(EXAMPLE)),
                encodings=encodings,legal=legal,one_in=legal//encodings)


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,indent=2))
