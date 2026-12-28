"""Reconstruct the physical pair and all six rows on one fixed input history."""
from dataclasses import dataclass
import json

from .native import CHOICE, TICK, UID, check, r


@dataclass(frozen=True)
class Step:
    action: int
    reading: int
    h: tuple
    base: tuple
    scores: tuple
    after: tuple


def archive():
    data = json.loads(r.source.SOURCE.read_bytes())
    check(data['seed']==r.source.SEED and data['gain']==96, 'world')
    return data


def recover(data):
    entry = {i:(a,c) for i,a,c in data['entry']}
    def find(start):
        i,side = UID,start
        while i not in entry:
            old = i
            i,side = divmod(data['donors'][i-data['first_child']][side],2)
            check(i<old,'lineage order')
        return entry[i][side]
    pair = find(0),find(1)
    check(len(r.decode(pair))==6,'width')
    return pair


def score(pair,h,base):
    genes,starts = r.source.model(pair)
    scores = tuple(x+96*sum(r.sign(v)*genes[t+2+k] for v,t in zip(h,starts,strict=True))
                   for k,x in enumerate(base))
    check(scores==tuple(r.score(r.decode(pair),h,base)[0]), 'motor scores')
    return scores


def best(scores):
    ranked = sorted(scores,reverse=True)
    return scores.index(ranked[0]),ranked[0]-ranked[1]


def clip(x):
    return min(1023,max(-1023,x))


def direct(recent,h):
    """Eliminate rows one to three using the last four input readings."""
    d,c,b,a = recent
    raw = -b+2*c-d-h[3]-h[4]
    expected = (a,a-b,a-2*b+c,c-d-h[3],clip(raw),a-b)
    check(max(map(abs,expected))<=1023,'unexpected clipping outside row five')
    return expected,raw


def update(pair,h,x):
    expected = r.update(r.decode(pair),h,x)
    genes,_ = r.source.model(pair)
    check(expected==tuple(r.source.e.next_hidden(genes,h,x)), 'dense update')
    return expected


def read(work,pair):
    history = [0,0,0]
    h = (0,)*6
    trace = []
    for j,line in enumerate((work/'inputs.txt').read_bytes().splitlines(),1):
        uid,tick,num,act,x,*values = map(int,line.split())
        v = tuple(values)
        check((uid,tick,num)==(UID,TICK-CHOICE+j,j) and len(v)==26 and x>0,'observation')
        step = Step(act,x,v[:6],v[6:13],v[13:20],v[20:])
        history.append(x)
        check(h==step.h and score(pair,h,step.base)==step.scores
              and best(step.scores)[0]==act, 'factual choice')
        check(update(pair,h,x)==step.after==direct(history[-4:],h)[0], 'observed state')
        trace.append(step)
        h = step.after
    check(len(trace)==CHOICE,'focal exposure')
    return trace


def replay(pair,trace,edit,delta,restore_at=None,restore=()):
    """Stop at a winner change. Restoration occurs just after the numbered update."""
    check(2<=edit<CHOICE and trace[edit-1].reading+delta>0,'private reading')
    h = (0,)*6
    history = [0,0,0]
    path = []
    first_score = first_action = 0
    for j,step in enumerate(trace,1):
        scores = score(pair,h,step.base)
        action,gap = best(scores)
        path.append(h)
        if scores!=step.scores and not first_score:
            first_score = j
        if step.action!=action:
            first_action = j
            break
        if j==CHOICE:
            break
        x = step.reading + (delta if j==edit else 0)
        history.append(x)
        after = update(pair,h,x)
        if restore_at is None or j<=restore_at:
            check(after==direct(history[-4:],h)[0], 'edited direct update')
        if j==restore_at:
            after = tuple(step.after[k] if k in restore else v for k,v in enumerate(after))
        h = after
    original,lead = best(step.scores)
    category = ('same' if not first_action else 'earlier' if first_action<CHOICE
                else 'hit' if (original,action)==(0,5) and min(lead,gap)>0 else 'other')
    result = dict(first_scores=first_score,first_winner=first_action,status=category,
                  act=original,alternative=action,lead=lead,gap=gap)
    return result,path,scores
