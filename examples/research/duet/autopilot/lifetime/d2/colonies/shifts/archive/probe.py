"""Paired voluntary acquisition in the detached four-state food ecology."""
from collections import Counter
from functools import lru_cache
from itertools import product

SIGNS = (-1, 1)
HISTORIES = tuple(product(SIGNS, repeat=3))
STAGES = ('complete', 'exposed', 'safe', 'first', 'common', 'ready', 'distinct',
          'different', 'paired')
COLUMNS = (*STAGES, 'natural_ready', 'natural', 'unfiltered', 'answers', 'swapped',
           'recent', 'intact', 'intact_energy', 'swapped_energy', 'recent_energy',
           'no_first_ready', 'no_first_paired', 'passes')


def check(ok, why):
    if not ok:
        raise ValueError(why)


@lru_cache(maxsize=32768)
def program(g, active=True):
    """Keep the original row numbers, suppress unreachable rows and impossible gains."""
    check(type(g) is int and 0 <= g < 1<<60 and active in (0,1), 'invalid table')
    check(all((g >> (3*i)) & 7 not in (2,5) for i in range(4)), 'nonthreshold row')
    mask = 3 if active else 1
    rows = [None]*4
    pending = [0]
    while pending:
        state = pending.pop()
        if rows[state] is not None:
            continue
        row = []
        for j in range(3*state,3*state+3):
            eat = (g >> j) & 1
            base = 12+4*j
            low = (g >> base) & mask
            high = (g >> (base+2)) & mask if eat and j%3 != 1 else low
            row.append((eat,low,high))
            pending.extend((low,high))
        rows[state] = tuple(row)
    return tuple(rows)


def preference(row):
    """Zero denotes no unique choice between the two signs."""
    return row[2][0]-row[0][0]


def signed(machine, state, energy, cue, paying, length):
    good_gathers = 0
    tail = []
    for j in range(length):
        take, loss, gain = machine[state][cue+1]
        rose = take and cue==paying
        energy += -1-take+take*(8 if rose else -8)
        if energy <= 0:
            return None
        state = gain if rose else loss
        good_gathers += rose
        if j >= length-2:
            tail.append((cue,take,int(rose)))
        cue = -cue
    return state, energy, bool(good_gathers), tail


def gap(machine, state, length):
    takes = 0
    for _ in range(length):
        eat, state, _ = machine[state][1]
        takes += eat
    return state, length+9*takes


def copy(machine, learn, test, c, a, b, first, omit):
    """At birth both copies have the same controller, private state and energy."""
    block = signed(machine,0,36,a,first,6+learn if omit else 6)
    if not block:
        return None
    s, energy, learned, _ = block
    first_correct = preference(machine[s]) == first
    s, cost = gap(machine,s,0 if omit else learn)
    if energy<=cost:
        return None
    block = signed(machine,s,energy-cost,b,c,6)
    if not block:
        return None
    s, energy, again, tail = block
    u, charge = gap(machine,s,test)
    if energy<=charge:
        return None
    safe = cost==(0 if omit else learn) and charge==test
    return u,energy-charge,learned and again,safe,first_correct,s,tail


def query(machine, state, target, energy):
    """Two separate signed probes. Terminal decisions count, as in the ledger."""
    hits = total = 0
    for cue in SIGNS:
        take = machine[state][cue+1][0]
        hits += take==(cue==target)
        after = energy-1-take+take*(8 if cue==target else -8)
        total += after-energy
    return hits,total


def pair(machine, learn, test, c, a, b, omit=False):
    """Same signed offers, same paying sign in block two, opposite test mappings."""
    left = copy(machine,learn,test,c,a,b,c,omit)
    right = copy(machine,learn,test,c,a,b,-c,omit)
    result = Counter()
    for arm,target in ((left,c),(right,-c)):
        if arm:
            result['answers'] += query(machine,arm[0],target,arm[1])[0]
    if not (left and right):
        return result
    result.update(complete=1,unfiltered=int(result['answers']==4))
    u,e,x,y,z,s,tail = left
    v,f,p,q,r,t,other = right
    gates = (x and p,y and q,z and r,preference(machine[s])==preference(machine[t])==c,
             tail==other)
    for name, passed in zip(STAGES[1:6],gates,strict=True):
        if not passed:
            return result
        result[name] = 1

    # Clamp only for the detached readout. Energy is absent from the controller.
    energy = min(e,f)
    result['natural_ready'] = int(e==f)
    sham = gap(machine,s,test),gap(machine,t,test)
    check(sham==((u,test),(v,test)),'sham changed the actual response')
    recent = 0
    for cue,_,rise in tail:
        recent = machine[recent][cue+1][1+rise]
    recent = gap(machine,recent,test)[0]
    for label,i,j in (('intact',u,v),('swapped',v,u),('recent',recent,recent)):
        h,w = query(machine,i,c,energy)
        k,d = query(machine,j,-c,energy)
        result[label] = h+k
        result[label+'_energy'] = w+d
    check(result['answers']==result['intact'] and result['recent']==2 and
          result['intact']+result['swapped']==4,'paired score conservation')
    result['distinct'] = int(s!=t)
    result['different'] = int(any(machine[u][i][0]!=machine[v][i][0] for i in (0,2)))
    result['paired'] = int(result['intact']==4)
    result['natural'] = result['paired']*result['natural_ready']
    return result


@lru_cache(maxsize=32768)
def _panel(machine,learn,test):
    total = Counter()
    for c,a,b in HISTORIES:
        data = pair(machine,learn,test,c,a,b)
        total.update(data)
        if data['paired']:
            omitted = pair(machine,learn,test,c,a,b,omit=True)
            total['no_first_ready'] += omitted['ready']
            total['no_first_paired'] += omitted['paired']
    total['passes'] = int(total['paired']==8)
    check(all(total[a]>=total[b] for a,b in zip(STAGES,STAGES[1:])), 'gate ordering')
    return tuple(total[k] for k in COLUMNS)


def assess(g, active=True, learn_gap=1, test_gap=1):
    """Eight pairs and 32 scheduled answers for one 60-bit table."""
    check(type(learn_gap) is int and type(test_gap) is int and
          learn_gap>0 and test_gap>0, 'gaps must be positive integers')
    return dict(zip(COLUMNS,_panel(program(g,active),learn_gap,test_gap),strict=True))


def candidate(g, active=True, test_gap=1):
    """Necessary condition for a full hit, never for partial or unfiltered screens."""
    check(type(test_gap) is int and test_gap>0, 'test gap')
    check(type(g) is int and 0 <= g < 1<<60 and active in (0,1), 'invalid table')
    if not active:
        return False
    rows = [(g >> k)&7 for k in (0,3,6,9)]
    if sorted(rows) != [1,1,4,4]:
        return False
    machine = program(g,active)
    if None in machine:
        return False
    pairs = {(rows[s], rows[gap(machine,s,test_gap)[0]]) for s in range(4)}
    return len(pairs)==4


def passes(g, active=True, learn_gap=1, test_gap=1):
    check(type(learn_gap) is int and learn_gap>0, 'learn gap')
    return candidate(g,active,test_gap) and bool(assess(g,active,learn_gap,test_gap)['passes'])
