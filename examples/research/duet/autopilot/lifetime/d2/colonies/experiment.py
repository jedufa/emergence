"""Reproduce the detached screen and closed-loop transfer, including extinct islands."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from itertools import product
from math import comb
from ..interrupt.audit import action, update
from ..physical.native import check

HERE = Path(__file__).resolve().parent
ARMS = ('full','two','clear','sham','scrambled','one','last')
SCHEDULES = ('regular','irregular')
SIGNS = (-1,1)
PIN = '62cb4e992f9006a0d9a18362c56360457847064bd71ea9f304a6d7ccc9893fc5'


def passed(g):
    if g < 0:
        return False
    for target, first, gap in product(SIGNS, SIGNS, (2,5)):
        state = 0
        for cue in [first,-first]+[0]*gap:
            state = update(g>>6, state, cue, int(cue == target))
        for cue in SIGNS:
            if action(g&63, state, cue) != 5*(cue == target):
                return False
    return True


def records():
    raw = (HERE/'pools.csv').read_bytes()
    check(sha256(raw).hexdigest() == PIN, 'pool archive drift')
    rows = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        d = {k:int(v) for k,v in r.items()}
        i,g,m = key = d['id'],d['gap'],d['mutate']
        check(key not in rows and d['live']==256+d['births']-d['deaths']-d['displaced'], 'population')
        check(0<=d['carriers']<=d['live']<=256 and (d['live']==0)==(d['draw']==-1), 'draw')
        check(d['ticks']<=4096 and (not d['live'] or d['ticks']==4096), 'termination')
        check(m or d['proposals']==d['accepted']==d['crossings']==0, 'mutation')
        check(g or d['blanks']==0,'unexpected blank')
        check(d['initial']==rows.get((i,0,0),d)['initial'], 'founder panel')
        if d['live']:
            check((d['first_generation']==0)==passed(d['founder']), 'ancestral trait')
            if passed(d['draw']):
                check(d['carriers']>0 and d['first_generation']>=0,'unrecorded crossing')
            if d['first_generation']>0:
                x,y = d['prior'], d['acquired']
                check(not passed(x) and passed(y) and (x^y).bit_count()==1, 'edit witness')
        rows[key] = d
    check(set(rows)==set(product(range(128),range(2),range(2))), 'incomplete schedule')
    return rows


def offers(seed, pattern):
    check(pattern in SCHEDULES,'schedule')
    lengths = (16,16,16) if pattern=='regular' else (20,24,16)
    gaps = {4:2,8:2,12:2} if pattern=='regular' else {3:3,11:5}
    for phase,n in enumerate(lengths):
        for packet in range(n//4):
            def order(pair):
                key = f'd2-voluntary-v1/{seed}/{pattern}/{phase}/{packet}/{pair}'
                return sha256(key.encode('ascii')).digest()
            for j,(cue,other) in enumerate(sorted(product(SIGNS,repeat=2),key=order)):
                pos = packet*4+j+1
                yield phase,pos,cue,other,False
                for k in range(gaps.get(pos,0)):
                    yield phase,0,0,0,k+1==gaps[pos]


def policy(g,arm):
    return {'one':12+64*1170, 'last':12}.get(arm,g)


def transition(g, arm, state, recent, cue, other, target, eat, rise, end):
    if arm=='last':
        return int((cue if rise else -cue)<0) if cue and eat else state
    if arm=='clear' and end:
        return 0
    if arm=='two':
        result = 0
        for a,b in (recent+[(cue,rise)])[-2:]:
            result = update(g>>6,result,a,b)
        return result
    bit = (other==target) if arm=='scrambled' and cue and eat else rise
    return update(g>>6,state,cue,int(bit))


def lifetime(g, arm, sign, tape, body=None):
    """If supplied, body yields actual signed balance changes, survival and native checks."""
    code = policy(g,arm)
    state, energy, recent = 0,36,[]
    count = Counter(copies=1)
    resumed=False
    for phase,pos,cue,other,end in tape:
        target = -sign if phase==1 else sign
        eat = action(code&63,state,cue)==5
        good = cue==target
        if body is None:
            change = -1-int(eat)+int(eat)*(8 if good else -8)
            energy += change
            alive = energy>0
        else:
            change, alive = body(code, state, cue, good, eat)
        count['ticks']+=1
        count['net']+=change
        count['harvests']+=eat
        if cue and pos<=16:
            count[f'reached{phase}']+=1
            count[f'correct{phase}']+=eat==good
            if pos>8:
                count[f'late{phase}']+=eat==good
        if resumed:
            check(cue!=0,'resumption')
            count['post']+=1
            count['post_correct']+=eat==good
            zero=action(code&63,0,cue)==5
            count['erase_change']+=eat!=zero
            count['erase_net_correct']+=int(eat==good)-int(zero==good)
        if not alive:
            count['deaths']+=1
            break
        state=transition(code,arm,state,recent,cue,other,target,eat,int(change>0),end)
        recent=(recent+[(cue,int(change>0))])[-2:]
        resumed=end
    return count


def qualifies(g, tests):
    if not passed(g):
        return False
    for by_arm in tests.values():
        a = by_arm['full']
        for k in (1,2):
            if a[f'late{k}']*2<=8*a['copies']:
                return False
            for b in (by_arm['two'],by_arm['scrambled']):
                if 10*(a[f'correct{k}']-b[f'correct{k}'])<16*a['copies'] or a['net']<=b['net']:
                    return False
    return True


def assess(g, seed):
    tests = {}
    for name in SCHEDULES:
        tape = list(offers(seed,name))
        tests[name] = {}
        for arm in ARMS:
            totals = Counter()
            for sign in SIGNS:
                totals.update(lifetime(g,arm,sign,tape))
            tests[name][arm] = totals
        check(tests[name]['sham']==tests[name]['full'], 'sham')
    return tests


def compare(x,y):
    a,b = len(x-y),len(y-x)
    p = sum(comb(a+b,j) for j in range(min(a,b)+1))*2/(2**(a+b))
    return dict(wins=a,losses=b,ties=128-a-b,paired_p=min(1.,p))


def summary():
    rows=records()
    output, hits, voluntary = {}, {}, {}
    for gap,m in product(range(2),repeat=2):
        name=f'{gap}{m}'
        samples=[rows[i,gap,m] for i in range(128)]
        live=[d for d in samples if d['live']]
        success=hits[name]={d['id'] for d in live if passed(d['draw'])}
        tests={d['id']:assess(d['draw'],d['id']) for d in live}
        check_set=voluntary[name]={d['id'] for d in live if qualifies(d['draw'],tests[d['id']])}
        data=output[name]=dict(survived=len(live),screen=sorted(success),voluntary=sorted(check_set),
            none_initial=[d['id'] for d in samples if not d['initial']],
            from_nonpassing=[i for i in sorted(success) if rows[i,gap,m]['first_generation']>0],
            totals={k:sum(d[k] for d in samples) for k in ('births','deaths','accepted','initial','carriers','live')})
        data['new']=sorted(success.intersection(data['none_initial']))
        data['new_voluntary']=sorted(check_set.intersection(data['none_initial']))
        if name=='11':
            for pattern in SCHEDULES:
                data[pattern]={}
                for arm in ARMS:
                    c=Counter()
                    for value in tests.values():
                        c.update(value[pattern][arm])
                    data[pattern][arm]=dict(c)
    for label,groups in (('imposed',hits),('earned',voluntary)):
        output[label]={k:compare(groups['11'],groups[k]) for k in ('10','01')}
    return output


if __name__=='__main__':
    import json
    print(json.dumps(summary(),indent=2,sort_keys=True))
