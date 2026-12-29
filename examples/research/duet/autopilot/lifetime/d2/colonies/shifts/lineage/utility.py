"""Common voluntary food tapes and paired resampling by entire quartet."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import ceil
from random import Random
import subprocess

from ..theory.rules import action,advance,check
from ..theory import exact
from .ancestry import bit_change,level,score,difference,path
from .traces import payment

RATES = (0,1,8)
N = 128
REPEATS = 4096


def rival(rule,start):
    """Relabel a simple strategy so birth state zero gives the chosen start."""
    # Fixed reversing and fixed holding differ at birth by the mode bit.
    if rule=='reverse':
        start |= 2
    g = 0
    for s,cue in product(range(4),(-1,0,1)):
        j = 3*s+1+cue
        take = action(s^start,cue)
        g |= take << j
        for rise in (0,1):
            t = advance(rule,s^start,cue,take and rise)
            g |= (t^start) << (12+4*j+2*rise)
    return g


def reference(g,tape,rate):
    """Independent Python calculation, including scheduled misses after death."""
    energy_delta = dead = hits = signed = 0
    assigned = 4*sum(c==0 for c,_ in tape)
    for sign,mode in product((-1,1),(0,1)):
        state,energy,returning = 0,64,False
        for cue,roll in tape:
            if cue==0:
                mode ^= roll<rate
                if mode:
                    sign = -sign
            take = g>>(3*state+1+cue)&1
            if cue and take==(cue==sign):
                signed += 1
                hits += returning
            gain = payment(take,cue,sign)
            energy += gain
            if energy<=0:
                break
            state = exact.destination(g,state,cue,gain>0)
            returning = not cue
        energy_delta += energy-64
        dead += energy<=0
    return energy_delta,dead,hits,assigned,signed


def evaluate(work,genomes):
    payload = ''.join(f'{g}\n' for g in sorted(genomes)).encode()
    output = subprocess.check_output([work/'utility'],input=payload,cwd=work)
    grouped = defaultdict(list)
    for line in output.splitlines():
        g,q,i,*data = map(int,line.split())
        check(i==len(grouped[g,q]), 'tape order')
        grouped[g,q].append(tuple(data))
    check(len(grouped)==len(genomes)*3,'schedule count')
    numbers = list(map(int,(work/'tapes.txt').read_text().splitlines()[0].split()))
    tape = list(zip(numbers[::2],numbers[1::2],strict=True))
    check(sum(c!=0 for c,_ in tape)==256 and tape[0][0] and tape[-1][0], 'tape')
    for g,q in product(sorted(genomes),RATES):
        check(len(grouped[g,q])==N and reference(g,tape,q)==grouped[g,q][0],
              'first-tape cross-check')
    return grouped


def summarize(rows):
    gain,deaths,hits,scheduled,correct = map(sum,zip(*rows,strict=True))
    lives = 4*len(rows)
    return dict(lives=lives,net=gain,mean_net=round(gain/lives,6),deaths=deaths,
                hits=hits,returns=scheduled,accuracy=round(hits/scheduled,6),
                signed_correct=correct,signed_accuracy=round(correct/(256*lives),6))


def contrast(grouped,weights,q):
    """Weights may describe either a paired delta or a four-way interaction."""
    check(sum(w for _,w in weights)==0, 'unbalanced contrast')
    rows = [grouped[g,q] for g,_ in weights]
    scales = [w for _,w in weights]
    differences = []
    for quartet in zip(*rows,strict=True):
        check(len({r[3] for r in quartet})==1, 'scheduled return count')
        values = [sum(w*r[k] for r,w in zip(quartet,scales,strict=True)) for k in (0,1,2)]
        differences.append((*values,quartet[0][3]))
    return tuple(differences)


def resampler():
    random = Random(153040071)
    indices = [random.choices(range(N),k=N) for _ in range(REPEATS)]

    @lru_cache(maxsize=256)
    def sums(values):
        return [sum(map(values.__getitem__,idx)) for idx in indices]

    def interval(num,den):
        estimates = sorted(a/b for a,b in zip(sums(num),sums(den),strict=True))
        return [round(x,6) for x in (sum(num)/sum(den),
                    estimates[ceil(REPEATS*.025)-1],estimates[ceil(REPEATS*.975)-1])]

    def report(rows):
        energy,mortality,hits,scheduled = zip(*rows,strict=True)
        return dict(net=interval(energy,(4,)*N),mortality=interval(mortality,(4,)*N),
                    accuracy=interval(hits,scheduled))
    return report


def branch(lives,shared,target):
    """At each step compare the actual word to the two-edit projection."""
    base = lives[shared].g
    changes = []
    for i in path(lives,target):
        x = lives[i]
        if i<=shared or x.g==lives[x.parent].g:
            continue
        p = lives[x.parent]
        bit = bit_change(p.g,x.g)
        projection = base ^ ((x.g^base)&((1<<13)|(1<<35)))
        changes.append(dict(id=x.id,tick=x.born,genome=hex(x.g),bit=bit,
                            witness=difference(p.g,x.g),paired=score(x.g),
                            projection_witness=difference(projection,x.g)))
    return changes


def study(work,lives,line,first,entry,shared):
    final = line[-1]
    def code(i):
        return lives[i].g

    base = code(shared)
    variants = dict(shared=base,bit13=base^(1<<13),bit35=base^(1<<35),
                    both=base^(1<<13)^(1<<35),first=code(first),
                    first_parent=code(lives[first].parent),
                    entry=code(entry),entry_parent=code(lives[entry].parent),
                    final=code(final))
    bit = bit_change(variants['entry_parent'],variants['entry'])
    variants['revert'] = variants['final']^(1<<bit)
    for rule in ('hold','reverse','switch'):
        for start in range(4):
            if rule!='switch' and start>1:
                continue
            variants[f'{rule}_{start}'] = rival(rule,start)
    names = defaultdict(list)
    for key,g in variants.items():
        names[g].append(key)
    genomes = set(map(code,line)) | set(variants.values())
    grouped = evaluate(work,genomes)
    rows = []
    for g,q in product(sorted(genomes),RATES):
        rows.append(dict(genome=hex(g),rate=q,names=','.join(names[g]),
                         paired=score(g),level=level(g),**summarize(grouped[g,q])))
    report = resampler()
    effects = {}
    pairs = [('entry','entry_parent'),('final','revert'),('first','first_parent'),
             ('bit13','shared'),('bit35','shared'),('both','bit35'),('both','bit13')]
    contrasts = {f'{a}_minus_{b}':[(a,1),(b,-1)] for a,b in pairs}
    contrasts['interaction'] = [('both',1),('shared',1),('bit13',-1),('bit35',-1)]
    for name,pair in contrasts.items():
        weights = [(variants[v],w) for v,w in pair]
        by_rate = {q:contrast(grouped,weights,q) for q in RATES}
        result = {str(q):report(v) for q,v in by_rate.items()}
        joint = []
        for slow,ind in zip(by_rate[1],by_rate[8],strict=True):
            check(slow[3]==ind[3], 'unmatched rates')
            joint.append(tuple(slow[k]-ind[k] for k in range(3))+(slow[3],))
        result['slow_minus_independent'] = report(tuple(joint))
        effects[name] = result
    background = dict(shared=shared,born=lives[shared].born,
                      first_route=branch(lives,shared,first),entry_route=branch(lives,shared,entry))
    return dict(variants={k:hex(v) for k,v in variants.items()},effects=effects,
                background=background,genomes=len(genomes),tapes=N,
                first_tape_checks=3*len(genomes),bootstrap=REPEATS),rows
