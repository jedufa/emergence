"""Event choices and interpretation use only paid traces and a constant study policy."""
from hashlib import sha256

ROLES = ('sham','cancel','reserve','extra')
LIMIT = 2
UNTIL = 3000
COST = 1+4*3+4*4

def draw(*args):
    return sha256(('/'.join(map(str,('birth-audit-v1',*args)))).encode()).hexdigest()

def select(rows,limit=LIMIT):
    if type(limit)!=int or not 1<=limit<=LIMIT: raise ValueError('invalid origin limit')
    pool=[r for r in rows if r['living'] and r['end']]
    order=sorted(pool,key=lambda r:draw(r['seed']))
    missed=[r for r in order if not r['forecast']]
    heads=missed[:1]
    return [r['seed'] for r in (heads+[r for r in order if r not in heads])[:limit]]

def nominate(seed,births,frames):
    available = [b for b in births if frames[b['tick']]['living']<512]
    picked=[]
    def blind(b): return draw(seed,b['uid'])
    def size(b): return frames[b['tick']]['living']
    def take(name,ok,key):
        choices=[b for b in available if ok(b)]
        if choices:
            item=min(choices,key=key)
            picked.append((name,item))
            available.remove(item)
    take('transmitted',lambda b:b['copies']>0,lambda b:(-b['copies'],size(b),blind(b)))
    take('untransmitted',lambda b:b['copies']==0,lambda b:(size(b),blind(b)))
    take('coverage',lambda b:True,blind)
    return dict(picked)

def contrast(ends):
    if set(ends)!=set(ROLES) or not all(type(v)==int and 0<=v<=512 for v in ends.values()):
        raise ValueError('incomplete or invalid outcome bundle')
    s,c,r,e=[bool(ends[k]) for k in ROLES]
    if c!=r: message='Cancellation depends on the immediate identifier policy.'
    elif e!=s: message='Changing identifier assignment alone also changed survival.'
    elif c!=s: message='Both cancellation variants changed survival in this context.'
    else: message='No change in binary survival in these comparisons.'
    return dict(sham_survives=s,cancel_change=s!=c,reserved_change=s!=r,
                allocation_sensitive=c!=r,extra_change=e!=s,any_change=len({s,c,r,e})>1,
                interpretation=message)

def follow(screen):
    hits={k:contrast(v) for k,v in screen.items() if contrast(v)['any_change']}
    def priority(k):
        x=hits[k]
        return not x['allocation_sensitive'],not x['extra_change'],not x['reserved_change'],k
    return min(hits,key=priority) if hits else None

def interpret(ends,replicas):
    original=contrast(ends)
    signals=[contrast(r) for r in replicas]
    with_sham=[x for x in signals if x['sham_survives']]
    features=['cancel_change','reserved_change','allocation_sensitive','extra_change']
    return dict(original=original,suffixes=len(signals),sham_survived=len(with_sham),
        failed_shams=len(signals)-len(with_sham),
        within_surviving_shams={k:sum(r[k] for r in with_sham) for k in features},
        complete_pattern_repeats=sum(all(x[k]==original[k] for k in features) for x in with_sham),
        caveat='A matched next ID aligns only one allocation. Costs and later paths may diverge.')
