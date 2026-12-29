"""Reconcile native recordings, then change arithmetic on copies only."""
from dataclasses import dataclass
import json

from .cohort import b, check, digest, r


@dataclass(frozen=True)
class Step:
    action: int
    energy: int  # zero means no update on the terminal decision
    state: tuple
    base: tuple
    scores: tuple


def best(scores):
    ordered = sorted(scores, reverse=True)
    return scores.index(ordered[0]), ordered[0]-ordered[1]


def dense_scores(model, state, base):
    genes, starts = model
    return tuple(x+96*sum(r.source.e.sign(h)*genes[k+2+i]
                          for k,h in zip(starts,state,strict=True))
                 for i,x in enumerate(base))


def read(work, cohort):
    """Compare every native state and score to two scalar calculations."""
    meta = json.loads((work/'native.json').read_bytes())
    raw, ticks = (work/'active').read_bytes(), (work/'births').read_bytes()
    check(meta['active']==digest(raw) and meta['births']==digest(ticks) and
          set(meta['sources'])=={'main','alt'} and len(set(meta['sources'].values()))==2,
          'native inputs')
    first = cohort.archive['first_child']
    born = dict(enumerate(map(int,ticks.splitlines()),first))
    check(len(born)==len(cohort.archive['donors']) and sorted(born.values())==list(born.values())
          and born[first]>57600 and max(born.values())<=72000, 'birth dates')
    lives = {i:[] for i in cohort.subjects}
    next_state = {i:(0,)*len(r.decode(cohort.pairs[i])) for i in lives}
    for line in raw.splitlines():
        uid,tick,choice,action,energy,*xs = map(int,line.split())
        trace, pair = lives[uid], cohort.pairs[uid]
        rows = r.decode(pair)
        n = len(rows)
        state, base = tuple(xs[:n]), tuple(xs[n:n+7])
        scores, post = tuple(xs[n+7:n+14]), tuple(xs[n+14:])
        check(choice==len(trace)+1 and tick==born[uid]+choice<=72000 and
              state==next_state[uid] and energy>=0, 'clock or private state')
        actual, winner, strict = r.score(rows,state,base)
        model = r.source.model(pair)
        check(tuple(actual)==scores==dense_scores(model,state,base) and
              winner==action and (winner,strict)==(best(scores)[0],best(scores)[1]>0),
              'score or action')
        if energy:
            check(post==r.update(rows,state,energy)==tuple(r.source.e.next_hidden(model[0],state,energy)),
                  'private update')
        else:
            check(not post, 'terminal update')
        next_state[uid] = post if energy else None
        trace.append(Step(action,energy,state,base,scores))
    for uid,trace in lives.items():
        end = uid in cohort.archive['last']
        check((next_state[uid] is not None)==end and
              (len(trace)==72000-born[uid] if end else bool(trace)), 'censoring')
        for child in cohort.children[uid]:
            j = born[child]-born[uid]-1
            check(0<=j<len(trace) and trace[j].action==0, 'reproductive timing')
    return meta, born, lives


def fifth(rows, state):
    if len(rows)<5:
        return (0,)*7
    return tuple(96*r.sign(state[4])*v for v in rows[4][2])


def adjust(scores, delta):
    return (scores[0]+delta,*scores[1:])


def removal(rows, step):
    """Strict changes after dropping row five at rest or at all seven actions."""
    vote = fifth(rows,step.state)
    rest = adjust(step.scores, -vote[0])
    mute = tuple(x-y for x,y in zip(step.scores,vote,strict=True))
    if len(rows)>=5:
        cold = (*step.state[:4],0,*step.state[5:])
        check(tuple(r.score(rows,cold,step.base)[0])==mute and rest==(mute[0],*step.scores[1:]),
              'removal check')
    before, margin = best(step.scores)
    def strict(scores):
        after, gap = best(scores)
        return (before,after,margin,gap) if before!=after and margin and gap else None
    return vote[0], strict(rest), strict(mute)


def exchange(left, right, delta):
    """Move only the changed rest contribution in each direction."""
    old, side_a = best(left)
    new, side_b = best(right)
    a, margin_a = best(adjust(left,delta))
    b, margin_b = best(adjust(right,-delta))
    return (old!=new and (a,b)==(new,old) and min(side_a,side_b,margin_a,margin_b)>0)


def first_change(rows, model, trace, start, replacement, stop):
    """Zero-based reading index. Stop is the number of observable choices."""
    check(0<=start<stop-1<len(trace) and min(trace[start].energy,replacement)>0, 'edit bounds')
    state = trace[start].state
    energy = replacement
    for j in range(start+1,stop):
        stepped = r.update(rows,state,energy)
        check(stepped==tuple(r.source.e.next_hidden(model[0],state,energy)), 'edited update')
        state, step = stepped, trace[j]
        if state==step.state:
            return 'merged', None
        edited, winner, _ = r.score(rows,state,step.base)
        check(tuple(edited)==dense_scores(model,state,step.base), 'edited scores')
        if winner!=step.action:
            delta = fifth(rows,state)[0]-fifth(rows,step.state)[0]
            transfer = exchange(step.scores,edited,delta)
            return 'changed', dict(edit=start+1, reading=trace[start].energy, substitute=replacement,
                choice=j+1, gap=j-start-1, before=step.action, after=winner,
                margin=best(step.scores)[1], altered_margin=best(edited)[1],
                rest_delta=delta, transfer=int(transfer))
        energy = step.energy
    return 'end', None


def strict(hit):
    return hit is not None and min(hit['margin'],hit['altered_margin'])>0


def original(pair, trace):
    """Test the preregistered reading on this individual's own history."""
    if len(trace)<b.TARGET:
        return 'short', None
    i = b.EDIT-1
    if trace[i].energy<=8:
        return 'low', None
    tape = [(s.action,s.energy,s.base) for s in trace[:b.TARGET]]
    check(first_change(r.decode(pair),r.source.model(pair),trace,i,trace[i].energy,b.TARGET)
          ==('merged',None), 'original sham')
    status, hit = first_change(r.decode(pair), r.source.model(pair),trace,i,trace[i].energy-8,b.TARGET)
    expected = b.f.dense(pair,tape,b.EDIT)
    check(expected==b.f.sparse(pair,tape,b.EDIT) and not expected[0]
          and expected[1]==(hit['choice'] if hit else 0), 'first difference')
    if not hit:
        return status,None
    if hit['choice']<b.TARGET:
        return 'early',hit
    check((hit['before'],hit['after'],hit['margin'],hit['altered_margin'])==expected[2:],
          'final contrast')
    return ('hit' if strict(hit) and (hit['before'],hit['after'])==(5,0) else 'other'), hit
