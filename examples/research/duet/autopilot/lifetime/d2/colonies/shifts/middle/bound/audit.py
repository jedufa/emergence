"""Reconstruct packets and replay all threshold tables in parallel integer bits."""
from hashlib import sha256
from itertools import product, permutations
import json

FIELDS='net survived ticks meals bad extreme mid0 mid1 mid2 hit0 hit1 hit2'.split()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def offers(task,repeat):
    """Independent expansion of the EIMF 1.1 draw addresses and packet rule."""
    def draw(*parts):
        key=['eimf.threshold.offers.v1',f'T{task}',10500000,repeat,57600,*parts]
        payload=json.dumps(key,separators=(',',':')).encode('ascii')
        return sha256(payload).digest()
    choices=list(permutations((16,24,32,40),2))
    first,second=choices[int.from_bytes(draw('durations'),'big')%len(choices)]
    counts=(2,4,2) if task==1 else (3,2,3)
    labels=[(j,k) for j in (-1,0,1) for k in range(counts[1+j])]
    packet_count=(first+second+16)//8
    packets=[sorted(labels,key=lambda x:draw('cue',i,16*x[0],x[1])) for i in range(packet_count)]
    for positive in (0,1):
        for i,packet in enumerate(packets):
            noise=draw('noise',i)[-1]&1
            phase=int(8*i>=first)+int(8*i>=first+second)
            middle=positive^(phase%2)
            for k,(cue,ordinal) in enumerate(packet):
                target=middle if not cue else int(cue==1)
                exceptional=task==2 and cue and ordinal==0
                actual=1-middle if exceptional else target
                decoy=1-noise if exceptional else (noise if not cue else target)
                yield task,repeat,positive,8*i+k,phase,cue,target,actual,decoy


def load(raw):
    """Match all nine input fields, then remove the decoy before evaluation."""
    expected=(row for t in (1,2) for r in range(64) for row in offers(t,r))
    paths=[[[] for _ in range(128)] for _ in (1,2)]
    for line,row in zip(raw.splitlines(),expected,strict=True):
        require(tuple(map(int,line.split()))==row,'packet mismatch')
        t,r,b,tick,phase,cue,target,good,_=row
        path=paths[t-1][2*r+b]
        require(tick==len(path),'nonconsecutive offers')
        path.append((phase,cue,target,good))
    for batch in paths:
        require(all(56<=len(path)<=88 for path in batch),'invalid duration')
    return paths


def rows():
    """Generate legal masks as initial or final contiguous segments."""
    low={(1<<k)-1 for k in range(4)}
    out=[]
    for mask in sorted(low|{7-v for v in low}):
        possible=[(0,1) if mask&(1<<k) else (0,) for k in range(3)]
        for down in product((0,1),repeat=3):
            for up in product(*possible):
                bits=sum((down[j]+2*up[j])*(4**j) for j in range(3))
                out.append((mask,bits))
    require(len(out)==len(set(out))==168,'row count')
    return sorted(out)


def expanded(key):
    """For each cue, supply the action and no-rise and rise destinations."""
    mask,bits=key
    return tuple(((mask>>j)&1,(bits>>(2*j))&1,(bits>>(2*j+1))&1) for j in range(3))


def canonical(key,task):
    """Drop the two physically impossible T1 input cases."""
    mask,bits=key
    if task==1:
        bits&=~2  # negative rises
        if mask&4:
            bits&=~16  # no rise after gathering the always-good positive food
    return mask,bits


def lookup(keys,full):
    """Build bit masks. Each position represents one ordered pair of rows."""
    n=len(keys)
    block=(1<<n)-1
    def flags(values):
        # Left row varies by blocks. Right row varies within each block.
        first=sum(block<<(i*n) for i,x in enumerate(values) if x)
        second=sum(1<<i for i,x in enumerate(values) if x)*(full//block)
        return first,second
    columns={}
    machines=[expanded(k) for k in keys]
    for j in range(3):
        data=[row[j] for row in machines]
        columns[j-1]=(flags([x[0] for x in data]),flags([x[1] for x in data]),
                      flags([x[2] if x[0] else x[1] for x in data]))
    return columns


def add(counter,where):
    """Add one only at marked table positions, with independent bit carries."""
    j=0
    while where:
        counter[j],where=counter[j]^where,counter[j]&where
        j+=1


def decode(counter,count):
    fields=[b.to_bytes((count+7)//8,'little') for b in counter]
    for byte in zip(*fields,strict=True):
        for bit in range(8):
            yield sum(((v>>bit)&1)<<i for i,v in enumerate(byte))


def parallel(paths,keys):
    """All decisions, costs and deaths, independently from the scalar driver.

    Signed eleven-bit energy minus one permits a sign-bit death check.
    From 64, at most 88 offers can reach at most 592. The smallest lethal
    energy is -9. Keep dead positions masked even as other paths continue.
    """
    count=len(keys)**2
    full=(1<<count)-1
    columns=lookup(keys,full)
    counters=[[0]*14 for _ in FIELDS[1:]]
    require(len(paths)<=128 and all(len(path)<=88 for path in paths),'counter bound')
    for path in paths:
        state,alive=0,full
        energy=[full]*6+[0]*5  # 63 in every position
        for phase,cue,target,good in path:
            choices=columns[cue]
            left,right=choices[0]
            take=((left&~state)|(right&state))&alive
            correct=take if target else alive^take
            add(counters[1],alive)
            add(counters[2],take)
            if not good:
                add(counters[3],take)
            if cue:
                add(counters[4],correct)
            else:
                add(counters[5+phase],alive)
                add(counters[8+phase],correct)
            # Rest payment -1 has every bit set. Select +6 or -10 on a take.
            payment=6 if good else -10
            carry=0
            for j,a in enumerate(energy):
                b=full if payment&(1<<j) else full^take
                energy[j]=a^b^carry
                carry=(a&b)|(carry&(a^b))
            alive&=~energy[-1]
            left,right=choices[1+good]
            state=(left&~state)|(right&state)
        add(counters[0],alive)
    expected=zip(*(decode(v,count) for v in counters),strict=True)
    for i,table in enumerate(product(keys,repeat=2)):
        record=next(expected)
        _,ticks,meals,bad=record[:4]
        yield table,(7*meals-16*bad-ticks,*record)
