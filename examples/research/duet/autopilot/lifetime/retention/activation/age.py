"""One-way score changes under the same age or the same parity."""
from collections import Counter

from . import decisions as d
from .cohort import b, check, r

GATES = ('age','parity')


def verify_states(rows, pair, traces, cohort):
    """Check all offsets by a separate scalar recurrence from birth."""
    expected = [(1,[]),(1,[(0,-1)]),(1,[(0,-1),(1,-1)]),
                (-1,[(0,-1),(1,1),(2,-1),(3,-1)]),(-1,[(3,1)])]
    check([row[:2] for row in rows]==expected, 'controller structure')
    peak = 0
    for uid,trace in traces.items():
        if b.f.pair_key(cohort.pairs[uid])!=pair:
            continue
        states = b.f.mechanism.linear([s.energy for s in trace[:-1]],5)
        for actual,calculated in zip(trace,states,strict=True):
            peak = max(peak,*map(abs,calculated))
            check(actual.state==calculated, 'closed form or clipping')
    return peak


def direction(rows, a, b):
    p,q = a.step,b.step
    check(p.state[:3]==q.state[:3], 'finite memory')
    changes = [96*(r.sign(q.state[i])-r.sign(p.state[i])) for i in (3,4)]
    rest = changes[1]*rows[4][2][0]
    direct = d.adjust(p.scores,rest)
    combined = tuple(v+changes[0]*rows[3][2][k]+changes[1]*rows[4][2][k]
                     for k,v in enumerate(p.scores))
    check(combined==tuple(r.score(rows,q.state,p.base)[0]) and
          rest==d.fifth(rows,q.state)[0]-d.fifth(rows,p.state)[0], 'exchange calculation')
    u,gap = d.best(p.scores)
    v,n = d.best(direct)
    w,m = d.best(combined)
    changed = u!=v and min(gap,n)>0
    crossed = u!=w and min(gap,m)>0
    same = changed and crossed and v==w
    deficit = max(direct[1:])-direct[0]
    signed = (deficit if u==0 else -deficit) if gap and rest else None
    return dict(different_state=p.state!=q.state, different_vote=bool(rest),
                different_action=p.action!=q.action, rest=changed, full=crossed,
                concordant=same, donor_action=same and v==q.action,
                signed=signed, vote_delta=rest, before=u, with_vote=v, with_state=w,
                margin=gap, vote_margin=n, state_margin=m)


class Check:
    def __init__(self):
        self.counts = Counter()
        self.recipients = set()
        self.people = set()
        self.births = set()
        self.first = self.closest = None
        self.equal_age = []

    def add(self, rows, left, right, depth, two_way):
        variable = len(set(left.readings[-depth:]))>1
        self.counts['pairs'] += 1
        self.counts['two_way'] += int(two_way)
        for a,b in ((left,right),(right,left)):
            result = direction(rows,a,b)
            for name in ('different_state','different_vote','different_action','rest','full',
                         'concordant','donor_action'):
                self.counts[name] += int(result[name])
            self.counts['birth'] += int(bool(a.children))
            self.counts['variable'] += int(variable)
            s = result['signed']
            if s is not None:
                key = (abs(s),a.key,b.key)
                if self.closest is None or key<self.closest[0]:
                    self.closest = key, result
            if result['concordant']:
                self.counts['concordant_variable'] += int(variable)
                self.counts['concordant_birth'] += int(bool(a.children))
                self.recipients.add(a.key)
                self.people.add(a.uid)
                if a.children:
                    self.births.add(a.key)
                if a.key[1]==b.key[1]:
                    self.equal_age.append((a.key,b.key))
                if self.first is None or (a.key,b.key)<self.first[0]:
                    self.first = (a.key,b.key), result

    def summary(self):
        names = ('pairs','two_way','different_state','different_vote','different_action',
                 'birth','variable','rest','full','concordant','donor_action',
                 'concordant_variable','concordant_birth')
        summary = {k:self.counts[k] for k in names}
        summary.update(directions=self.counts['pairs']*2, individuals=len(self.people),
                       decisions=len(self.recipients), parent_decisions=len(self.births))
        if self.equal_age:
            summary['equal_age_examples'] = sorted(self.equal_age)
        if self.first is not None:
            (a,b),result = self.first
            summary['first'] = dict(recipient=a,donor=b,**result)
        elif self.closest is not None:
            (_,a,b),result = self.closest
            summary['closest'] = dict(recipient=a,donor=b,**result)
        return summary
