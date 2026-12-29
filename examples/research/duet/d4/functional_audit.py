"""Reconstruct challenge-entry decisions from raw frames without the native solver.

Run against a private functional output directory. Both placements have
identical ordinary features and private histories on their first decision.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from struct import unpack_from

from . import audit, functional as f, run as r
from .garden_verify import draw, rotate
from .subjects_audit import length, sign


def weather(seed):
    # W32 world ID 1, semantic epoch 3, first challenge tick.
    a = seed ^ rotate(1,13) ^ rotate(57600,3) ^ 0x9e3779b9 ^ 3
    b = rotate(seed,11) ^ rotate(1,19) ^ rotate(57600,9) ^ 0xbb67ae85
    a = (a+rotate(b,15)) & 0xffffffff
    b ^= rotate(a,21)
    return (a+rotate(b,9)) & 0xffffffff, b


def ordinary(frame, j, uid, e, age, key):
    """Update just the occupied site, including simultaneous neighbor flux."""
    def value(offset, site):
        return unpack_from('<H',frame,offset+2*site)[0]
    u = value(23744,j)
    y,x = divmod(u,32)
    north,south = (u-32)%1024,(u+32)%1024
    east,west = 32*y+(x+1)%32,32*y+(x-1)%32
    r.require(value(192,u)==j, 'occupancy')
    before = value(6336,u)
    waste = max(0,before-1+sum(int((value(6336,k)-before)/4) for k in (north,east,south,west)))
    load = min(4095,value(8384,u)+value(10432,u))
    stock = max(0,value(2240,u)-(max(1,load//32) if load else 0))
    impact = max(0,load-1)
    terrain = frame[21696+u]
    cap, growth, _, jungle = draw(key,0x30,u,0)
    increment = max(0,1+growth%4+(terrain==0)-waste//32)
    stock = min(96+cap%64-8*terrain, stock+((increment+1)//2 if stock<32 else increment))
    active = max(0,frame[20672+u]-1)
    if 0 < unpack_from('<Q',frame,12480+8*u)[0] <= 57600:
        active = 4
    jungle = min(63,max(0,frame[22720+u]+(jungle%8==0)-(jungle%8==1)))
    scent = max(0,value(4288,u)-1)
    features = [32,e//8-16,value(25792,j)//4-16,stock//4-16,active*8-16,jungle-16,
                impact//4-16,-16,scent//4-16,waste//4-16,age//8-16,
                16 if value(192,north)==65535 else -16,16 if value(192,east)==65535 else -16,
                16 if uid%2 else -16,-16,stock-impact-8*terrain]
    out = []
    for a in range(7):
        weights = sum((unpack_from('<4b',frame,191744+4*((a*4+i)*512+j)) for i in range(4)),())
        r.require(weights[14]==0, 'clock mask')
        out.append(sum(w*min(127,max(-128,v)) for w,v in zip(weights,features,strict=True)))
    return out


def reconstruct(frame, prior, seed, examples):
    r.require(unpack_from('<2Q',frame)==(1,57600) and unpack_from('<Q',frame,104)==(seed,), 'header')
    key = weather(seed)
    pos, p = 265472, 0
    seen = set()
    rows = [Counter(),Counter()]
    for j in range(512):
        if not (frame[31936+j//8] >> (j%8)) & 1:
            continue
        for row in rows:
            row['sampled'] += 1
        uid, = unpack_from('<Q',frame,32000+j*8)
        age, = unpack_from('<H',frame,26816+j*2)
        e, = unpack_from('<h',frame,24768+j*2)
        n, bases = 0, [0]*90
        for _ in range(2):
            width, = unpack_from('<i',frame,pos)
            r.require(0 <= width <= 6, 'width')
            n = max(width,n)
            for i,v in enumerate(unpack_from(f'<{length(width)}b',frame,pos+4)):
                bases[i] += v
            pos += 4+length(width)
        pos += 16  # silent counters
        h = unpack_from(f'<{n}i',frame,pos)
        pos += 4*n
        r.require(unpack_from('<i',frame,pos)==(age,) and unpack_from('<Qi',prior,p)==(uid,age), 'identity')
        past = unpack_from(f'<{min(age,6)}i',frame,pos+4)
        pos += 4+4*min(age,6)
        meal = unpack_from('<i',frame,pos+4)[0] if age else 0
        pos += 8*min(age,2)
        p += 12
        history = [unpack_from(f'<{n+1}i',prior,p+4*(n+1)*i) for i in range(min(age,7))]
        p += 4*(n+1)*len(history)
        r.require(past == tuple(x[0] for x in history[:6]) and (not age or e==past[0]), 'history')
        if not meal:
            continue
        row = rows[int(meal>0)]
        row['meals'] += 1
        if age < 2:
            continue
        # Derive the total debit from the energy ledger, independently of h.fees.
        c, k = past[1]+meal-e, abs(meal)
        r.require(c in (1,2), 'harvest cost')
        if k <= c or e+c-k < 1 or e+c+k > 1023:
            continue
        row['eligible'] += 1
        row['zero_width'] += not n
        scores = ordinary(frame,j,uid,e,age,key)
        def step(state, v):
            return tuple(min(1023,max(-1023,v*sign(bases[length(i)]) + sum(
                sign(bases[length(i)+9+2*b])*state[b] for b in range(i+1)))) for i in range(n))
        def evaluate(delta):
            motions, choices = [], []
            for s in (1,0,-1):
                prev = step(history[1][1:], e+c-s*k+delta)
                state = step(prev, e+delta)
                if delta==0 and s*k==meal:
                    r.require(prev==history[0][1:] and state==h, 'factual private state')
                private = [96*sum(sign(v)*bases[length(i)+2+a] for i,v in enumerate(state))
                           for a in range(7)]
                motions.append(private)
                motor = [a+b for a,b in zip(scores,private)]
                choices.append(motor.index(max(motor)))
            return motions, choices
        motions, (g,o,l) = evaluate(0)
        if uid in examples:
            shown = examples[uid]
            seen.add(uid)
            r.require(shown['ordinary']==scores and shown['private']==motions and
                      shown['bases']==bases[:length(n)] and shown['prior']==list(history[1][1:])
                      and (shown['debit'],shown['signed_food'],shown['current'])==(c,meal,e), 'entry example')
        row['silent'] += motions[0]==motions[1]==motions[2]
        row['changed'] += motions[0]!=motions[2]
        row['different'] += g!=l
        row['omitted_gain'] += g!=o
        row['omitted_loss'] += l!=o
        row['move_gain'] += 1<=g<=4 and not 1<=l<=4
        row['move_loss'] += 1<=l<=4 and not 1<=g<=4
        levels = e+c-k>16 and e+c+k<=1007
        row['levels'] += levels
        if (g==5)!=(l==5):
            which = 'gain' if g==5 else 'loss'
            row[which] += 1
            known = n>=2 and not bases[9] and not bases[21] and (
                sign(bases[10])==-sign(bases[0])*sign(bases[19]) and
                (bases[17]-bases[12])*sign(bases[10])>0)
            row[which+'_other'] += not known
            if levels:
                row['level_'+which] += all((x==5)==(y==5) for d in (-16,16)
                                           for x,y in zip(evaluate(d)[1][::2], (g,l)))
    r.require((pos,p)==(len(frame),len(prior)) and seen==examples.keys(), 'frame coverage')
    return rows


def check(source, cohort, work):
    result = f.check(source,cohort,work)
    path, roots = f.inputs(source,cohort)
    rows = audit.rows(work/'functional.csv')
    examples = json.loads((work/'examples.json').read_text())
    totals = Counter()
    for x in roots:
        if not int(x['entry_active']):
            continue
        seed = x['seed']
        dest = work/seed
        for name in ('entry','entry.prior'):
            r.require(r.digest(dest/name)==x[name.replace('.','_')+'_sha256'], 'entry hashes')
        spots = {s['uid']:s for s in examples if s['seed']==seed and not s['phase'] and not s['shift']}
        a,b = reconstruct((dest/'entry').read_bytes(),(dest/'entry.prior').read_bytes(),int(seed),spots)
        for t in rows:
            if t['seed']==seed and t['phase']=='0':
                y = b if int(t['positive']) else a
                r.require(all(int(t[k])==y[k] for k in f.COUNTS), 'entry contrast')
        totals.update(a)
        totals.update(b)
    r.require(all(result['entry']['totals'][k]==totals[k] for k in f.COUNTS if k!='sampled'), 'entry totals')
    return dict(parent=r.digest(path), origins=result['entrants'], decisions=totals['sampled']//2,
                counters=result['entry']['totals'], driver=r.digest(Path(__file__)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('cohort')
    cli.add_argument('work',type=Path)
    print(json.dumps(check(**vars(cli.parse_args())),sort_keys=True,indent=2))
