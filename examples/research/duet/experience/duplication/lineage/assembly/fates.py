"""Bound whole-strand ancestry from the completed mutation-free challenges."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.lineage.assembly import twin
a=twin.a


def agents(frame,n,digest):
    """Read the binary snapshot written by bias/replay.cpp, verifying hidden state."""
    data=frame.read_bytes()
    assert sha256(data).hexdigest()==digest
    pos=a.decoder.STATE_BYTES
    def ints(count):
        nonlocal pos
        v=struct.unpack_from('<'+'i'*count,data,pos)
        pos+=4*count
        return v
    for _ in range(n):
        sides=[]
        for _ in range(2):
            width,=ints(1)
            assert 0<=width<=6
            count=a.decoder.length(width)
            sites=struct.unpack_from('<'+'b'*count,data,pos)
            assert all(-3<=v<=3 for v in sites)
            pos+=count
            sides.append((width,sites))
        ints(4)
        net=a.decoder.express(*sides)
        hidden=ints(len(net))
        age,=ints(1)
        assert age>=0
        history=ints(min(6,age))
        ints(2*min(age,2))
        h,_=a.decoder.evaluate(net,history)
        assert tuple(h)==hidden
        yield tuple(s for _,s in sides)
    assert pos==len(data)


def fork(trace):
    for r in a.read(HERE/'data/receipt.csv'):
        if r['file'] in ('frame.births.csv','frame.alive.csv','frame.entry'):
            assert sha256((trace/r['file']).read_bytes()).hexdigest()==r['sha256']
    alive=a.read(trace/'frame.alive.csv')
    slots={int(r['agent']):int(r['slot']) for r in alive}
    assert sorted(slots.values())==list(range(512))
    signed={}
    for r,marks in twin.descent(trace):
        if r.agent in slots:
            signed[slots[r.agent]]=tuple((tuple(a.decode(a.actual(r,i))[1]),marks[i]) for i in (0,1))
    pairs=list(agents(trace/'frame.entry',512,a.decoder.EXPECTED))
    assert pairs==[tuple(s for s,_ in signed[j]) for j in range(512)]
    return [signed[j] for j in range(512)]


def lookup(start,mask):
    choices=defaultdict(set)
    pairs=[]
    for original in start:
        pair=[]
        for strand,flags in original:
            v=list(strand)
            for i,k in enumerate(twin.SITES):
                if mask&flags&(1<<i):
                    assert v[k]==-1
                    v[k]=0
            choices[tuple(v)].add(flags)
            pair.append(tuple(v))
        pairs.append(tuple(pair))
    return choices,pairs


def summarize(field,mask,pairs,lookup,known=None):
    labels=['old','later','both','full_later','later_36','later_45','later_47']
    def tags(f):
        return [bool(f&1),bool(f&14),bool(f&1 and f&14),(f&14)==14,bool(f&2),bool(f&4),bool(f&8)]
    def at(j,i,v):
        if known is not None:
            return {known[j][i][1]}
        return lookup[v]
    total=Counter()
    for j,pair in enumerate(pairs):
        for i,v in enumerate(pair):
            possibilities=at(j,i,v)
            assert possibilities
            total['ambiguous']+=len(possibilities)>1
            for key,states in zip(labels,zip(*(tags(f) for f in possibilities))):
                total[key+'_certain']+=all(states)
                total[key+'_possible']+=any(states)
        net=a.decoder.express(*[(a.LENGTH[len(v)],v) for v in pair])
        p=a.decoder.coefficients(net)
        total['row2_DD']+=len(net)>=3 and tuple(p[2][:3])==a.DD
        if len(net)>=4:
            total['row3_present']+=1
            total['row3_DD']+=tuple(p[3][:4])==(*a.DD,0)
            total['row3_direct']+=len(set(net[3][2]))>1
            total['row3_rest_gather']+=net[3][2][0]!=net[3][2][5]
    unique={v for pair in pairs for v in pair}
    row={'field':field,'clear':mask,'alive':len(pairs),'strands':2*len(pairs),
         'distinct':len(unique),'ambiguous':total['ambiguous']}
    for key in labels:
        for suffix in ('_certain','_possible'):
            row[key+suffix]=total[key+suffix]
    for key in ('row2_DD','row3_present','row3_DD','row3_direct','row3_rest_gather'):
        row[key]=total[key]
    return row


def terminal(field,mask,end,mapping):
    # Strand ordering does not affect the sign of a sum or motor readout.
    pairs=Counter(tuple(sorted(pair)) for pair in end)
    for (x,y),count in sorted(pairs.items()):
        row=[field,mask,count]
        for s in (x,y):
            net=a.decoder.express((a.LENGTH[len(s)],s),(0,[]))
            p=a.decoder.coefficients(net)
            row.extend([''.join(str(v+3) for v in s),a.nums(sorted(mapping[s])),
                        a.nums(p[3][:4]) if len(net)>3 else ''])
        net=a.decoder.express((a.LENGTH[len(x)],x),(a.LENGTH[len(y)],y))
        p=a.decoder.coefficients(net)
        for k in (2,3):
            row.extend([a.nums(p[k][:k+1]),a.nums(net[k][2])] if len(net)>k else ['',''])
        yield row


def study(trace,challenge,out):
    cohort=fork(trace)
    records=a.read(challenge/'twin_fields.csv')
    twin.controls(records)
    result=[]
    survivors=[]
    for mask in (0,14):
        mapping,start=lookup(cohort,mask)
        result.append(summarize('fork',mask,start,mapping,cohort))
        for r in records:
            if int(r['mask'])!=mask:
                continue
            field=r['field']
            end=list(agents(challenge/f'frame.{field}.{mask}.2',int(r['active']),r['sha256']))
            result.append(summarize(field,mask,end,mapping))
            survivors.extend(terminal(field,mask,end,mapping))
    a.write(out,'twin_terminal.csv',['field','clear','agents','strand0','labels0','alone0',
                                     'strand1','labels1','alone1','third','motor3',
                                     'fourth','motor4'],survivors)
    a.write(out,'twin_fates.csv',result[0].keys(),[r.values() for r in result])
    print('Verified all final physical strands and hidden values for both sets of fields.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path)
    p.add_argument('challenge',type=Path)
    q=p.parse_args()
    study(q.trace,q.challenge,q.challenge)
