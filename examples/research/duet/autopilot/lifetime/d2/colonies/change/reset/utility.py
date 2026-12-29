"""One-bit editing on fresh closed-loop tapes. Population files are read-only."""
from collections import Counter
import json
from .census import ARMS, HERE, SIGNS, census, classify, label, retained
from ... import lineage as l

TAPES = range(79162370000,79162370256)


def schedule(seed):
    stream = l.uniform64(seed)
    def draw(n):
        while True:
            x = next(stream)
            if x >= 2**64 % n:
                return x%n
    for offer in range(128):
        cue = 2*draw(2)-1
        flip = draw(32)==0
        blanks = 2+2*draw(2) if draw(6)==0 else 0
        yield cue, flip and offer>0, blanks if offer else 0


def tape(offers, target, reverse):
    for cue, flip, blanks in offers:
        for _ in range(blanks):
            yield 0,0
        if bool(blanks and reverse)!=flip:
            target = -target
        yield cue,target


def play(g, events):
    s, energy = 0,36
    log = []
    for cue, target in events:
        eat = (g>>(3*s+1+cue))&1
        delta = -1-eat+eat*(8 if cue and cue==target else -8)
        log.append((cue,target,energy,s,eat,delta))
        energy += delta
        if energy<=0:
            break
        s = (g>>(8+6*s+2*cue+(delta>0)))&1
    return log


def observe(stats, log):
    change = sum(r[-1] for r in log)
    final = 36+change
    stats['lives'] += 1
    stats['ticks'] += len(log)
    stats['deaths'] += final<=0
    stats['living'] += max(0,final)
    stats['net'] += change
    stats['scheduled'] += 128
    for k,(cue,target,_,_,eat,_) in enumerate(log):
        stats['gathers'] += eat
        if cue:
            stats['reached'] += 1
            stats['correct'] += eat==(cue==target)
            if k and not log[k-1][0]:
                stats['resumed'] += 1
                stats['resumed_correct'] += eat==(cue==target)
    return max(0,final)


def first_resume(stats, g, events, reset, hold):
    at = next((i for i in range(1,len(events)) if not events[i-1][0] and events[i][0]),None)
    if at is None:
        stats['no_gap'] += 1
        return None
    if min(len(reset),len(hold))<=at:
        l.require(len(reset)==len(hold),'death before first opportunity differed')
        stats['missed'] += 1
        return None
    a,b = reset[at],hold[at]
    l.require(a[:3]==b[:3] and all(x[4:]==y[4:] for x,y in zip(reset[:at],hold[:at])),
              'prior path differed')
    # Only the state is exchanged at this decision. Use the original score bits.
    swap = l.read(g,b[3],a[0])
    l.require(swap==b[4] and l.read(g,a[3],a[0])==a[4], 'state exchange')
    stats['reached'] += 1
    stats['changed'] += swap!=a[4]
    stats['reset_correct'] += a[4]==(a[0]==a[1])
    stats['hold_correct'] += b[4]==(b[0]==b[1])
    stats['reset_minus_hold_energy'] += a[5]-b[5]
    return at


def directions(deltas):
    return [sum(x>0 for x in deltas),deltas.count(0),sum(x<0 for x in deltas)]


def assess(g, tapes):
    hold = retained(g)
    bit = hold ^ g
    restored = hold ^ bit
    out, diffs = {}, {}
    for gap, name in ARMS.items():
        stats = {k:Counter() for k in ('reset','hold','first')}
        diffs[name] = []
        for j, pair in enumerate(tapes[name]):
            net = 0
            for polarity,events in zip(SIGNS,pair):
                reset, keep = play(g,events), play(hold,events)
                sham = play(g ^ 0,events)
                l.require(sham==reset==play(restored,events),'sham or restoration mismatch')
                net += observe(stats['reset'],reset)-observe(stats['hold'],keep)
                at = first_resume(stats['first'],g,events,reset,keep)
                if j==0 and polarity==-1 and at is not None:
                    stats['example'] = dict(index=at,reset=reset[max(0,at-5):at+2],
                                            hold=keep[max(0,at-5):at+2])
            diffs[name].append(net)
        stats['wins_ties_losses'] = directions(diffs[name])
        stats['net_living_difference'] = sum(diffs[name])
        out[name] = stats
    interaction = [r-s for r,s in zip(diffs['reversing'],diffs['stable'])]
    out['change_in_difference'] = sum(interaction)
    out['interaction_signs'] = directions(interaction)
    out['prediction'] = sum(diffs['reversing'])>0>sum(diffs['stable']) and sum(interaction)>0
    return out


def evaluate():
    original = census(HERE/'pools.csv')
    l.require(original==json.loads((HERE/'results.json').read_text()),'census mismatch')
    offers = [list(schedule(i)) for i in TAPES]
    tapes = {name:[[list(tape(seq,s,gap==3)) for s in SIGNS] for seq in offers]
             for gap,name in ARMS.items()}
    result = {}
    for code in sorted(map(int,original['edits'])):
        key = label(classify(code))
        data = assess(code,tapes)
        entry = result.setdefault(key,dict(codes=[],assay=data))
        l.require(entry['assay']==data,'within-variant disagreement')
        entry['codes'].append(code)
    return result


if __name__=='__main__':
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
