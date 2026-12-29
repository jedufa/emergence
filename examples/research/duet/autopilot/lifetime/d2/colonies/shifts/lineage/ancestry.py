"""Pedigree validation, functional ancestry and population-wide class changes."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import cache

from ..archive import probe
from ..theory import exact
from ..theory.rules import check

END = 65536
TARGET = 878175086299854945


@dataclass(slots=True)
class Life:
    id: int
    g: int
    parent: int
    born: int
    end: int
    status: str
    births: int
    sign: int
    mode: int
    root: int = 0
    generation: int = 0
    level: int = 0

    @property
    def turns(self):
        return min(END,self.end) - self.born


@cache
def level(g):
    """Check both classifications behaviorally for every observed word."""
    k = exact.classify(g)
    check((k >= 1) == (exact.first_error(g) is None), 'fixed observer mismatch')
    check((k == 2) == any(exact.universal(g,s) for s in range(4)), 'switch mismatch')
    return k


def read_lives(work, lines):
    lives = [Life(0,0,0,0,0,'-',0,0,0)]
    with (work/'lives.txt').open() as f:
        for record in f:
            i,g,p,start,end,why,n,sign,mode = record.split()
            x = Life(int(i),int(g),int(p),int(start),int(end),why,int(n),int(sign),int(mode))
            check(len(lives)==x.id and 0<=x.parent<x.id, 'parent order')
            check(x.born>=lives[-1].born and x.turns>=0, 'residence')
            check(x.status in ('X','L','D') and (x.end>END)==(x.status=='L'), 'status')
            check((x.parent==0)==(x.id<=256)==(x.born==0), 'founder')
            parent = lives[x.parent]
            if x.parent:
                check(parent.born<x.born<=parent.end, 'conception outside parental life')
                check((x.g ^ parent.g).bit_count()<=1, 'multi-bit mutation')
            x.root = parent.root or x.id
            x.generation = parent.generation+bool(x.parent)
            x.level = level(x.g)
            lives.append(x)
    children = Counter(x.parent for x in lives[1:])
    check(all(children[x.id]==x.births for x in lives[1:]), 'child count')
    draws = dict(tuple(map(int,s.split())) for s in (work/'draws.txt').read_text().splitlines())
    check(tuple(draws)==(4096,16384,END) and lives[draws[END]].g==TARGET, 'draw')
    snapshots = []
    for line in lines.splitlines():
        bits = line.split()
        tick,n,births,dead,removed,turns = map(int,bits[4:10])
        draw = lives[draws[tick]]
        residents = [x for x in lives[1:] if x.born<=tick<x.end]
        check(draw in residents and draw.g==int(bits[17],16), 'rank mismatch')
        hist = {int(s.split(b',')[0],16):int(s.split(b',')[1]) for s in bits[18:]}
        check(len(residents)==n and Counter(x.g for x in residents)==hist, 'pedigree census')
        group = [x for x in lives[1:] if x.born<=tick]
        statuses = Counter(x.status for x in group if x.end<=tick)
        check((len(group),statuses['D'],statuses['X'])==(births+256,dead,removed), 'population')
        check(sum(min(tick,x.end)-x.born for x in group)==turns, 'action count')
        check(sum(x.g!=lives[x.parent].g for x in group if x.parent)==int(bits[12]), 'edits')
        snapshots.append(dict(tick=tick,live=n,founders=len({x.root for x in residents}),
                              fixed_or_better=sum(x.level>=1 for x in residents),
                              full=sum(x.level==2 for x in residents),draw=draw.id,
                              genome=hex(draw.g),rank=int(bits[16]),rank_founder=draw.root,
                              generation=draw.generation))
    return lives,snapshots


def path(lives,i):
    result = []
    while i:
        result.append(i)
        i = lives[i].parent
    return result[::-1]


def common(lives,i,j):
    return max(set(path(lives,i)).intersection(path(lives,j)),default=0)


def bit_change(a,b):
    if a==b:
        return None
    diff = a^b
    check(diff.bit_count()==1, 'expected single edit')
    return diff.bit_length()-1


def describe_bit(a,b):
    bit = bit_change(a,b)
    if bit is None:
        return {}
    action = bit<12
    j = bit if action else (bit-12)//4
    k = (bit-12)%4
    offset = bit if action else bit-(k%2)
    mask = 1 if action else 3
    return dict(bit=bit, state=j//3, cue=j%3-1,
                update='action' if action else ('rise' if k>=2 else 'no_rise'),
                before=(a>>offset)&mask, after=(b>>offset)&mask)


@cache
def difference(a,b):
    """Shortest action witness on common outcomes, ignoring attrition.

    Signed gathers may rise or fail. Blanks never rise and cannot be
    adjacent or occur at birth. A/B are gains and a/b harmful gathers.
    A sign alone is a rest. '?' indicates the query cue.
    """
    seen = set()
    queue = deque([(0,0,False,'')])
    while queue:
        s,t,allow,prefix = queue.popleft()
        if (s,t,allow) in seen:
            continue
        seen.add((s,t,allow))
        for cue in ((-1,0,1) if allow else (-1,1)):
            u = a >> (3*s+cue+1) & 1
            v = b >> (3*t+cue+1) & 1
            token = '-.+'[cue+1]
            if u!=v:
                return prefix+'?'+token
            for rise in range(1+int(u and cue!=0)):
                sign = 'ab'[cue>0]
                letter = (sign.upper() if rise else sign) if u and cue else token
                queue.append((exact.destination(a,s,cue,rise),exact.destination(b,t,cue,rise),
                              cue!=0,prefix+letter))
    return ''


@cache
def score(g):
    return probe.assess(g)['paired']


def route(lives,line):
    records, seen, prior, bits = [], set(), set(), Counter()
    changed = reacquired = visible = back = restored = 0
    for i in line:
        x = lives[i]
        p = lives[x.parent]
        bit = bit_change(p.g,x.g) if x.parent else None
        if bit is not None:
            changed += 1
            witness = difference(p.g,x.g)
            visible += bool(witness)
            back += bool(bits[bit])
            restored += int(bits[bit]%2==1)
            reacquired += x.g in seen
            bits[bit] += 1
            edit = describe_bit(p.g,x.g)
        else:
            witness,edit = '',{}
        records.append(dict(id=x.id,parent=x.parent,born=x.born,end=x.end,
                            status=x.status,births=x.births,generation=x.generation,
                            genome=hex(x.g),paired=score(x.g),level=x.level,
                            bit=bit,state=edit.get('state'),cue=edit.get('cue'),
                            update=edit.get('update'),before=edit.get('before'),
                            after=edit.get('after'),witness=witness,
                            return_word=int(x.g in seen and bit is not None),
                            prior_bit_edits=bits[bit]-1 if bit is not None else None,
                            witness_if_13=difference(x.g,x.g^(1<<13)),
                            witness_if_35=difference(x.g,x.g^(1<<35))))
        seen.add(x.g)
        prior.add(x.level)
    return records,dict(generations=len(line)-1,genomes=len(seen),edits=changed,
                        observable_edits=visible,behaviorally_silent=changed-visible,
                        distinct_bits=len(bits),reused_bits=back,
                        edit_restores_founder_allele=restored,
                        edit_restores_earlier_word=reacquired,levels=sorted(prior))


def population(lives,threshold,terminal):
    """An entry begins a contiguous branch. A loss is a child off that branch."""
    root = [0]*len(lives)
    nearest = [0]*len(lives)
    delta = [0]*(END+2)
    entries, losses, observed = [], [], []
    for x in lives[1:]:
        p = x.parent
        nearest[x.id] = nearest[p]
        if x.level < threshold:
            if root[p]:
                losses.append(x)
            continue
        observed.append(x)
        delta[x.born] += 1
        delta[x.end] -= 1
        if not root[p]:
            entries.append(x)
        root[x.id] = root[p] or x.id
        nearest[x.id] = x.id
    episodes = []
    n = peak = 0
    for tick in range(END+1):
        m = n+delta[tick]
        if n>0 and not m:
            episodes[-1][1] = tick
        elif m>0 and not n:
            episodes.append([tick,None])
        n = m
        peak = max(peak,n)
    occupants = Counter(root[x.id] for x in observed if x.end>END)
    member = Counter(root[x.id] for x in observed)
    last = defaultdict(int)
    for x in observed:
        r = root[x.id]
        last[r] = max(last[r],x.end)
    origin = root[terminal]
    events = []
    for x in entries:
        previous = nearest[x.parent]
        events.append(dict(threshold=threshold,id=x.id,parent=x.parent,born=x.born,
                           genome=hex(x.g),level=x.level,founder=x.root,previous=previous,
                           restored=int(bool(previous) and lives[previous].g==x.g),
                           bit=bit_change(lives[x.parent].g,x.g) if x.parent else None,
                           turns=x.turns,births=x.births,branch_size=member[x.id],
                           end=last[x.id],final=occupants[x.id]))
    stats = dict(threshold=threshold,genomes=len({x.g for x in observed}),
                 carriers=len(observed),with_turn=sum(x.turns>0 for x in observed),
                 founder_lines=sorted({x.root for x in entries}),entries=len(entries),
                 new_on_path=sum(not e['previous'] for e in events),
                 distinct_entry_genomes=len({x.g for x in entries}),
                 entry_bits=dict(sorted(Counter(e['bit'] for e in events).items())),
                 direct_restore=sum(e['restored'] for e in events),
                 branches_reaching_end=len(occupants),final=n,peak=peak,
                 exits=len(losses),loss_with_turn=sum(x.turns>0 for x in losses),
                 entry_with_turn=sum(x.turns>0 for x in entries),
                 first_entry=events[0],terminal_entry=next(e for e in events if e['id']==origin),
                 episodes=episodes)
    return events,stats


def terminal_family(lives,entry):
    """Descendants need not retain the exact phenotype."""
    counts = [int(x.status=='L') for x in lives]
    size = sum(counts)
    for x in reversed(lives[1:]):
        if x.parent:
            counts[x.parent] += counts[x.id]
    last = max(i for i,n in enumerate(counts) if n==size)
    rows = []
    for i in dict.fromkeys((lives[entry].root,entry,last)):
        inside = bytearray(len(lives))
        for x in lives[1:]:
            inside[x.id] = (x.id==i or inside[x.parent])
        takeover = max(x.end for x in lives[1:] if not inside[x.id])
        rows.append(dict(id=i,born=lives[i].born,level=lives[i].level,
                         final_descendants=counts[i],all_descended_since=takeover))
    return dict(last_common=last,clades=rows)
