"""Reconstruct the first exact mixed endpoint draw's genealogy in a temporary build."""
from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
POOL = 5000345
GENOME = 467577862810277985
PIN = 'e81315f2625cc8f3ffb236eedbf8ba1476c4fbb697b7347e61f801a6551b745d'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def instrument(text):
    """Emit the enabled birth graph and the exact slot-to-link map at the final cut."""
    def edit(old, new):
        nonlocal text
        check(text.count(old) == 1, 'source anchor drift')
        text = text.replace(old, new)

    edit('x.gap=2+2*pick(food,2);',
         '{ constexpr int lengths[]={1,2,4,5}; x.gap=lengths[pick(food,4)]; }')
    edit('gap=0, seen=0;', 'gap=0, seen=0, link=-1;')
    edit('    std::array<Cell,N> cells;', '''
    struct Link { int parent, born; Word genome; };
    std::vector<Link> links;
    std::array<Cell,N> cells;''')
    edit('x={duplicate(a,b,pick(init,4096)),2*pick(signs,2)-1};', '''
        x={duplicate(a,b,pick(init,4096)),2*pick(signs,2)-1};
        x.link=int(links.size());
        links.push_back({-1,0,x.g});''')
    edit('kids.push_back({g,2*pick(signs,2)-1});','''
                kids.push_back({g,2*pick(signs,2)-1});
                kids.back().link=int(links.size());
                links.push_back({x.link,tick+1,g});''')
    # Post hoc observation of the sampled link, verified independently below.
    edit('                x.energy+=delta;',r"""
                if (enabled && x.link==301195)
                    std::cerr<<"trace "<<tick+1<<' '<<cue<<' '<<x.sign<<' '<<x.energy
                             <<' '<<x.state<<' '<<eat<<' '<<delta<<'\n';
                x.energy+=delta;""")
    edit('        int rank=live?pick(draw,live):-1;',r'''
        int rank=live?pick(draw,live):-1;
        if (enabled && cut==65536) {
            std::cerr.unsetf(std::ios_base::unitbuf);
            for (auto& x:cells) if (x.energy>0) std::cerr<<x.link<<' ';
            std::cerr<<'\n';
            for (auto& z:links) std::cerr<<z.parent<<' '<<z.born<<' '<<z.genome<<'\n';
        }''')
    return text


def run(root, ledger):
    raw = ledger.read_bytes() if ledger else b''.join(
        (root/'mixed'/f'{j}.txt').read_bytes() for j in range(4))
    check(sha256(raw).hexdigest()==PIN, 'wrong mixed ledger')
    expected = b''.join(s for s in raw.splitlines(True) if s.startswith(f'{POOL} '.encode()))
    text = instrument((root/'evolve.cpp').read_text())
    with tempfile.TemporaryDirectory() as d:
        src = Path(d)/'observe.cpp'
        src.write_text(text)
        exe = src.with_suffix('')
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O2',str(src),'-o',str(exe)],
                       check=True, timeout=90)
        replay = subprocess.run([exe,str(POOL),str(POOL+1)], capture_output=True, check=True, timeout=90)
    check(replay.stdout==expected and len(expected.splitlines())==6, 'checkpoint disagreement')
    return expected,replay.stderr


def read(g, s, cue, good):
    index = 3*s+1+cue
    take = g >> index & 1
    return take, (g >> (12+4*index+2*int(take and good))) & 3


@lru_cache(maxsize=131072)
def deviation(g):
    """Shortest action mismatch to the only possible initial preference, or None."""
    low, high = (read(g,0,c,False)[0] for c in (-1,1))
    if low==high:
        return 'initial'
    preferred = high-low
    # Stage 0 is birth. Stage 1 allows the first blank. Stage 2 allows repeats.
    queue = deque([(0,preferred,0,'')])
    seen = set()
    while queue:
        s, target, stage, path = queue.popleft()
        if (s,target,stage) in seen:
            continue
        seen.add((s,target,stage))
        for symbol,cue,good in [('a',-1,False),('A',-1,True),('b',1,False),('B',1,True),('.',0,False)]:
            if cue==0 and stage==0:
                continue
            take, after = read(g,s,cue,good)
            if take != (cue==target):
                return path+symbol
            flip = (take and not good) or (cue==0 and stage==1)
            queue.append((after, -target if flip else target, 1 if cue else 2, path+symbol))
    return None


def valid(g):
    return 0 <= g < 2**60 and all(g >> i & 7 not in (2,5) for i in range(0,12,3))


def family(founder, end):
    """Enumerate all observed allele combinations after factoring out silent writes."""
    check((founder^end) & 4095 == 0, 'different action rows')
    visible, silent = [], []
    for bit in range(12,60):
        if (founder^end) >> bit & 1:
            # Write on a gain while resting. No combination can enable that action.
            dead = (bit%4 >= 2 and not (end >> ((bit-12)//4) & 1))
            (silent if dead else visible).append(bit)
    check(len(visible)==12, 'unexpected enumeration size')
    solutions = []
    for code in range(1<<len(visible)):
        g = founder
        for j,b in enumerate(visible):
            if code >> j & 1:
                g ^= 1<<b
        if deviation(g) is None:
            solutions.append(code)
    return dict(visible=visible,silent=silent,passing_masks=solutions)


def chain(links, leaf):
    line = []
    while leaf >= 0:
        line.append(leaf)
        leaf = links[leaf][0]
    return line[::-1]


def record(ledger, graph):
    *_,final = ledger.splitlines()
    pool,enabled,cut,tick,births,dead,displaced,_,_,live,draw,*genomes = map(int,final.split())
    check((pool,enabled,tick,cut) == (POOL,1,65536,65536) and live==256+births-dead-displaced,
          'wrong checkpoint')
    raw = graph.splitlines()
    tape = [list(map(int,x.split()[1:])) for x in raw if x.startswith(b'trace ')]
    slots,*lines = [x for x in raw if not x.startswith(b'trace ')]
    ids = list(map(int,slots.split()))
    links = [tuple(map(int,line.split())) for line in lines]
    check(len(set(ids))==len(ids)==live and len(links)==births+256, 'birth count')
    check([links[i][2] for i in ids]==genomes and genomes[draw]==GENOME,'resident mismatch')
    first = None
    exact_births = 0
    for i,(parent,t,g) in enumerate(links):
        check(valid(g),'invalid action row')
        if i<256:
            check(parent==-1 and t==0 and deviation(g) is not None, 'initial carrier')
            continue
        check(0<=parent<i and links[parent][1]<t<=tick and links[i-1][1]<=t, 'birth time')
        check((links[parent][2]^g).bit_count()<=1, 'multiple edits')
        if deviation(g) is None:
            if first is None:
                first = t
            exact_births += 1
    check(ids[draw]==301195,'wrong observed link')
    line = chain(links,ids[draw])
    founder = links[line[0]][2]
    mutations = []
    for k,i in enumerate(line[1:],1):
        parent,t,g = links[i]
        old = links[parent][2]
        if g != old:
            mutations.append([k,t,(g^old).bit_length()-1])
    roots = Counter()
    for i in ids:
        if deviation(links[i][2]) is None:
            branch = chain(links,i)
            start = next(j+1 for j in reversed(range(len(branch)))
                         if deviation(links[branch[j]][2]) is not None)
            node = branch[start]
            roots[(branch[0],links[node][1],node)] += 1
    return dict(pool=pool,ledger_sha256=sha256(ledger).hexdigest(),
                graph_sha256=sha256(graph).hexdigest(), active_births=births,
                first_exact_birth_tick=first, exact_births=exact_births,
                endpoint_groups=[list(k)+[v] for k,v in sorted(roots.items())],
                rank=draw,founder_slot=line[0], founder=founder, generations=len(line)-1,
                born=links[line[-1]][1], draw=genomes[draw], edits=mutations,
                life=tape, observed=observe(tape,links[line[-1]][1]),
                subset_test=family(founder, GENOME), transitions=transitions(founder,mutations))


def transitions(g, edits):
    events = []
    last = -1
    for generation,tick,bit in edits:
        check(0<=bit<60 and last<generation,'bad edit')
        last=generation
        other = g^(1<<bit)
        check(valid(other),'invalid edit')
        if (deviation(g) is None) != (deviation(other) is None):
            failed = g if deviation(g) else other
            regained = failed^(1<<bit)
            check(deviation(regained) is None and deviation(regained^(1<<bit)), 'reverse check')
            events.append(dict(generation=generation,tick=tick,bit=bit,prior=g,child=other,
                               gain=deviation(other) is None,witness=deviation(failed),
                               draw_flip_witness=deviation(GENOME^(1<<bit))))
        g=other
    check(g==GENOME and deviation(g) is None,'draw recovery')
    return events


def observe(tape,born):
    """Audit the sampled cell and locate a first divergence on each one-bit copy."""
    check(len(tape)==65536-born and tape[0][1]!=0,'lifetime coverage')
    state, energy, pref, blank = 0,36,-1,False
    counts = Counter(births=0)
    hold = None
    alt = {k:0 for k in (13,33,37,57)}
    first = {}
    for j,(tick,cue,sign,before,private,eat,delta) in enumerate(tape,1):
        check((tick,before,private)==(born+j,energy,state),'state continuity')
        check(cue in (-1,0,1) and sign in (-1,1),'physical inputs')
        good = cue==sign
        take,state = read(GENOME,state,cue,good)
        check(take==eat==(cue==pref) and delta==-1-eat+eat*(8 if good else -8),'action')
        for k in list(alt):
            other,alt[k] = read(GENOME^(1<<k),alt[k],cue,good)
            if other!=eat:
                first[str(k)]=j
                del alt[k]
        if not cue and not blank:
            hold = private
        if cue and blank:
            no_write = read(GENOME,hold,cue,good)[0]
            check(no_write != take,'gap readout')
            counts['held_correct']+=int(no_write==good)
            counts['immediate_advantage']+=delta-(-1-no_write+no_write*(8 if good else -8))
        energy+=delta
        check(energy>0,'unobserved death')
        if energy>=72:
            energy-=36
            counts['births']+=1
        counts['food']+=int(cue!=0)
        counts['gaps']+=int(not cue and not blank)
        counts['resumed']+=int(cue!=0 and blank)
        counts['resumed_correct']+=int(cue!=0 and blank and eat==good)
        counts['correct']+=int(cue!=0 and eat==good)
        counts['harmful_gather']+=int(eat and not good)
        if eat and not good or not cue and not blank:
            pref=-pref
        blank=not cue
    return dict(counts, end_energy=energy, first_difference=first)


def validate(data):
    check(data['pool']==POOL and data['draw']==GENOME, 'target')
    check(observe(data['life'],data['born'])==data['observed'],'sampled decisions')
    check(transitions(data['founder'],data['edits'])==data['transitions'], 'edited lineage')
    check(data['subset_test']==family(data['founder'],GENOME), 'subset mismatch')
    check(data['edits'][-1][0]<=data['generations'] and data['edits'][-1][1]<=data['born'],
          'terminal generation')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay',action='store_true')
    cli.add_argument('--ledger',type=Path,help='optional combined mixed ledger for replay')
    args=cli.parse_args()
    prior=json.loads((HERE/'ancestry.json').read_bytes())
    validate(prior)
    if args.replay or args.ledger:
        check(record(*run(HERE.parent,args.ledger))==prior, 'genealogy mismatch')
    print(prior['pool'],prior['generations'],len(prior['edits']),len(prior['transitions']))
