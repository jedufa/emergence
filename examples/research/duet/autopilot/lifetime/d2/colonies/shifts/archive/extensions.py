"""Specificity tests and external controls. No population receives these policies."""
from collections import Counter
from itertools import product
from . import probe as p

MODES = ('second','third','fourth','transfer')
RIVALS = ('persist','toggle','once','reset','recall','relation')


def witness(initial):
    """Four legal states. A harmful harvest toggles both preference and mode."""
    p.check(initial in p.SIGNS,'initial preference')
    g = 0
    for s,cue in product(range(4),(-1,0,1)):
        i = 3*s+1+cue
        eat = cue==(initial if s%2==0 else -initial)
        g |= eat << i
        for rise in (0,1):
            if cue==0:
                target = s^(s>>1)
            else:
                target = s^3 if eat and not rise else s
            g |= target << (12+4*i+2*rise)
    return g


class Rival:
    """Every conclusion uses only observations while alive. No phase or target input."""
    def __init__(self, kind, initial):
        self.kind = kind
        self.current = self.initial = initial
        self.before = self.original = None
        self.predict_flip = self.in_gap = self.seen_gap = False

    def eat(self, cue):
        return int(cue==self.current)

    def update(self, cue, ate, rose):
        if not cue:
            if self.kind=='toggle' or (self.kind=='once' and not self.in_gap):
                self.current *= -1
            if self.kind=='reset':
                self.current = self.initial
            if not self.in_gap:
                if self.kind=='recall' and self.seen_gap and self.original is not None:
                    self.current = self.original
                if self.kind=='relation':
                    if not self.seen_gap:
                        self.before = self.current
                    if self.predict_flip:
                        self.current *= -1
            self.in_gap = self.seen_gap = True
        else:
            self.in_gap = False
            if ate:
                self.current = cue if rose else -cue
                if self.original is None and rose:
                    self.original = self.current
                if self.before is not None:
                    self.predict_flip = self.before != self.current
                    self.before = None


def schedule(mode,learn,test):
    """Return one pair of target sequences for each balanced context."""
    p.check(mode in MODES and learn>0 and test>0, 'unknown test')
    if mode=='transfer':
        for c,y,a,b,d in product(p.SIGNS, repeat=5):
            yield (a,b,d), (learn,0,test), (c,c,y), (-c,c,y), y!=c
    else:
        n = MODES.index(mode)+2
        for c,*order in product(p.SIGNS,repeat=n+1):
            reverse = tuple(c*(-1 if j%2 else 1) for j in reversed(range(n)))
            yield order,(learn,)+(1,)*(n-2)+(test,), (c,)*n, reverse, False


def branch(machine,kind,initial,order,gaps,pay,energy=36):
    """Separate physical walker from the primary scorer for a cross-check."""
    state, eligible, history = 0,True,[]
    rival = Rival(kind,initial) if kind else None

    def action(cue):
        return rival.eat(cue) if rival else machine[state][cue+1][0]

    for start,length,sign in zip(order,gaps,pay,strict=True):
        evidence, tail = 0, []
        for tick in range(6+length):
            cue = start*(-1 if tick%2 else 1) if tick<6 else 0
            take = action(cue)
            delta = -1-take
            if take:
                delta += 8 if cue==sign else -8
            energy += delta
            if energy<=0:
                return None
            if cue:
                evidence += int(delta>0)
                tail.append((cue,take,delta>0))
            else:
                eligible &= not take
            if rival:
                rival.update(cue,take,delta>0)
            else:
                state = machine[state][cue+1][1+int(delta>0)]
            if tick==5:
                eligible &= bool(evidence) and action(sign)==1 and action(-sign)==0
                history.append(tail[-2:])
    return energy,eligible,history,[action(q) for q in p.SIGNS]


def challenge(g,active=True,mode='third',*,kind=None,initial=1,learn=1,test=1,machine=None,all_gaps=None,energy=36):
    """One exact 60-bit table, or an external reference rule if g is None."""
    if machine is not None:
        p.check(g is None and kind is None,'duplicate policies')
    elif g is not None:
        p.check(kind is None,'duplicate policies')
        machine = p.program(g,active)
    else:
        p.check(kind in RIVALS and initial in p.SIGNS,'reference')
    counts = Counter()
    for order,gaps,steady,reverse,changed in schedule(mode,learn,test):
        if all_gaps is not None:
            p.check(mode!='transfer' and all_gaps>0, 'uniform gap length')
            gaps=(all_gaps,)*len(gaps)
        prefix = 'changed_' if changed else 'same_'
        counts['pairs']+=1
        counts[prefix+'pairs']+=1
        left,right = [branch(machine,kind,initial,order,gaps,pay,energy) for pay in (steady,reverse)]
        c = steady[-1]
        scores = []
        for copy,sign in ((left,c),(right,-c)):
            scores.append(sum(int(a==(q==sign)) for a,q in zip(copy[3],p.SIGNS)) if copy else 0)
        counts['answers'] += sum(scores)
        counts[prefix+'answers'] += sum(scores)
        if left is None or right is None:
            continue
        counts['complete']+=1
        counts['unfiltered']+=int(sum(scores)==4)
        match = 2 if mode=='transfer' else 1
        if not (left[1] and right[1] and left[2][-match:]==right[2][-match:]):
            continue
        counts['ready']+=1
        counts[prefix+'ready']+=1
        # The lower energy is used for both probes and never enters a decision.
        balance = min(left[0],right[0])
        for actions,sign in ((left[3],c),(right[3],-c)):
            for a,q in zip(actions,p.SIGNS,strict=True):
                value = balance-1-a+a*(8 if q==sign else -8)
                counts['energy']+=value-balance
        correct = int(sum(scores)==4)
        counts['paired']+=correct
        counts[prefix+'paired']+=correct
        counts['natural']+=correct*int(left[0]==right[0])
    counts['passes']=int(counts['paired']==counts['pairs'])
    fields = ['pairs','answers','ready','paired','natural','complete','energy','unfiltered','passes']
    if mode=='transfer':
        fields.extend(f'{name}_{key}' for name in ('same','changed')
                      for key in ('pairs','answers','ready','paired'))
    return {k:counts[k] for k in fields}
