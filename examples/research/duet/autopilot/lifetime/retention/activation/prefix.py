"""Cross recorded states only between identical controllers after matching real readings."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

from . import age, decisions as d
from .cohort import HERE, b, check, digest, identify, r
from .run import compare

DEPTHS = (6,12,24,83)


@dataclass(frozen=True)
class Moment:
    uid: int
    tick: int
    step: d.Step
    readings: tuple
    children: tuple

    @property
    def key(self):
        return self.uid, len(self.readings)+1


def suffix(a, b):
    length = 0
    for x,y in zip(reversed(a),reversed(b)):
        if x!=y:
            break
        length += 1
    return length


def cross(rows, own, other):
    recalculated = tuple(r.score(rows,other.state,own.base)[0])
    check(recalculated==tuple(x+y-z for x,y,z in zip(own.base,other.scores,other.base,strict=True)),
          'state transfer')
    return recalculated


def contrast(rows, a, b):
    p,q = a.step,b.step
    x,y = cross(rows,p,q),cross(rows,q,p)
    u,v = p.action,q.action
    t,m = d.best(x)
    w,n = d.best(y)
    transfer = u!=v and (t,w)==(v,u) and min(m,n,d.best(p.scores)[1],d.best(q.scores)[1])>0
    delta = d.fifth(rows,q.state)[0]-d.fifth(rows,p.state)[0]
    offset = {s-t for s,t in zip(p.base,q.base,strict=True)}
    return dict(state=p.state!=q.state, motor=p.scores!=x, winners=u!=v,
                equal_base=p.base==q.base, equal_offset=len(offset)==1,
                equal_age=a.key[1]==b.key[1],
                equal_gap={u,v}=={0,5} and p.base[0]-p.base[5]==q.base[0]-q.base[5],
                transfer=transfer, fifth=transfer and d.exchange(p.scores,q.scores,delta),
                parent=bool(a.children or b.children), fatal=not p.energy or not q.energy)


class Tally:
    def __init__(self):
        self.counts = Counter()
        self.parents = set()
        self.decisions = set()
        self.people = set()
        self.dyads = set()
        self.witness = {}

    def add(self, a, b, labels):
        self.counts['pairs'] += 1
        for key,val in labels.items():
            self.counts[key] += int(val)
            if key.startswith('equal_') or key in ('parent','fatal'):
                self.counts[key+'_transfers'] += int(val and labels['transfer'])
        if not labels['transfer']:
            return
        self.dyads.add((a.uid,b.uid))
        for x in (a,b):
            self.decisions.add(x.key)
            self.people.add(x.uid)
            if x.children:
                self.parents.add(x.key)
        common = suffix(a.readings,b.readings)
        rank = (-common,a.key,b.key)
        for k in ('transfer','equal_base','equal_offset','equal_gap','equal_age','parent'):
            if labels[k] and (k not in self.witness or rank<self.witness[k]):
                self.witness[k] = rank

    def summary(self):
        metrics = ('pairs','state','motor','winners','transfer','fifth')
        controls = ('equal_base','equal_offset','equal_age','equal_gap','parent','fatal')
        record = {k:self.counts[k] for k in metrics+controls+tuple(k+'_transfers' for k in controls)}
        return dict(**record, individuals=len(self.people), individual_pairs=len(self.dyads),
                    decisions=len(self.decisions), parent_decisions=len(self.parents),
                    parents=len({i for i,j in self.parents}),
                    longest=-self.witness['transfer'][0] if self.witness else 0)


def moments(cohort,born,traces):
    target = b.f.pair_key(cohort.pairs[b.UID])
    out = {}
    for i,trace in traces.items():
        if b.f.pair_key(cohort.pairs[i])!=target:
            continue
        check(i in cohort.carriers and r.decode(cohort.pairs[i])==r.decode(target), 'controller')
        kids = defaultdict(list)
        for child in cohort.children[i]:
            kids[born[child]].append(child)
        readings = tuple(step.energy for step in trace)
        for j in range(min(DEPTHS)+1,len(trace)):
            tick = born[i]+j+1
            moment = Moment(i,tick,trace[j],readings[:j],tuple(kids[tick]))
            out[moment.key] = moment
    return target,out


def witness(rows, a, b):
    def describe(own, other):
        p = own.step
        return dict(uid=own.uid, choice=own.key[1], tick=own.tick, children=own.children,
                    fatal=not p.energy, readings=own.readings, state=p.state, base=p.base,
                    scores=p.scores, action=p.action, crossed=cross(rows,p,other.step))
    return dict(common=suffix(a.readings,b.readings), labels=contrast(rows,a,b),
                left=describe(a,b), right=describe(b,a))


def details(rows,a,b):
    common = suffix(a.readings,b.readings)
    p,q = a.step,b.step
    return dict(left=a.uid, left_choice=a.key[1], right=b.uid, right_choice=b.key[1],
                common=common, distinct_values=len(set(a.readings[-common:])),
                parity=int(a.key[1]%2==b.key[1]%2), left_action=p.action,right_action=q.action,
                left_margin=d.best(p.scores)[1], right_margin=d.best(q.scores)[1],
                left_crossed=d.best(cross(rows,p,q))[1], right_crossed=d.best(cross(rows,q,p))[1],
                fifth=int(contrast(rows,a,b)['fifth']))


def record(x):
    def seq(xs):
        return ' '.join(map(str,xs))
    p = x.step
    return dict(uid=x.uid,choice=x.key[1],tick=x.tick,children=seq(x.children),
                action=p.action,energy=p.energy,state=seq(p.state),base=seq(p.base),
                scores=seq(p.scores),readings=seq(x.readings))


def generate(work):
    cohort = identify()
    meta,born,traces = d.read(work,cohort)
    primary = json.loads((HERE/'summary.json').read_bytes())
    check(meta==primary['native'], 'wrong recording')
    pair,all_moments = moments(cohort,born,traces)
    rows = r.decode(pair)
    peak = age.verify_states(rows,pair,traces,cohort)
    tables, controls, transfers = [], [], []
    examples, saved = {}, set()
    for depth in DEPTHS:
        pools = {'all':Tally(), 'nonfocal':Tally()}
        age_checks = {g:age.Check() for g in age.GATES}
        batches = defaultdict(list)
        eligible = Counter()
        for x in all_moments.values():
            if len(x.readings)>depth:
                batches[x.readings[-depth:]].append(x)
                eligible[x.uid] += 1
        for batch in batches.values():
            for a,c in combinations(batch,2):
                if a.uid==c.uid:
                    continue
                check(a.uid<c.uid,'order')
                labels = contrast(rows,a,c)
                pools['all'].add(a,c,labels)
                if b.UID not in (a.uid,c.uid):
                    pools['nonfocal'].add(a,c,labels)
                    if labels['transfer'] and depth==min(DEPTHS):
                        transfers.append(details(rows,a,c))
                        saved.update((a.key,c.key))
                    if a.key[1]%2==c.key[1]%2:
                        age_checks['parity'].add(rows,a,c,depth,labels['transfer'])
                        if labels['equal_age']:
                            age_checks['age'].add(rows,a,c,depth,labels['transfer'])
        for gate,counts in age_checks.items():
            reply = counts.summary()
            controls.append(dict(gate=gate,depth=depth,**reply))
            for endpoints in reply.get('equal_age_examples',[]):
                saved.update(endpoints)
            for key in ('first','closest'):
                if key in reply:
                    saved.update((reply[key]['recipient'],reply[key]['donor']))
        for name,pool in pools.items():
            counts = [n for i,n in eligible.items() if name=='all' or i!=b.UID]
            rec = dict(group=name,depth=depth,eligible=len(counts),actions=sum(counts),**pool.summary())
            tables.append(rec)
            if name=='nonfocal' and depth==min(DEPTHS):
                for key,(n,u,v) in pool.witness.items():
                    tag = '-'.join(map(str,(*u,*v)))
                    rec[key+'_example'] = tag
                    if tag not in examples:
                        examples[tag] = witness(rows,all_moments[u],all_moments[v])
                    check(examples[tag]['common']==-n and -n>=depth, 'suffix length')
    evidence = {'transfers.csv':r.source.table(sorted(transfers,key=lambda x:
                (x['left'],x['left_choice'],x['right'],x['right_choice']))),
                'moments.csv':r.source.table([record(all_moments[k]) for k in sorted(saved)])}
    result = dict(protocol='duet.retention.prefix.v1', plan=digest((HERE/'PREFIX.md').read_bytes()),
                  hashes={k:digest(v) for k,v in evidence.items()},
                  seed=cohort.archive['seed'], native=meta, pair=pair, counts=tables, examples=examples)
    extra = dict(protocol='duet.retention.age.v1', plan=digest((HERE/'AGE.md').read_bytes()),
                 matching_plan=result['plan'], counts=controls, peak=peak,
                 equal_parity=sum(x['parity'] for x in transfers),
                 varying=sum(x['distinct_values']>1 for x in transfers))
    for name,obj in (('prefix',result),('age',extra)):
        evidence[name+'.json'] = (json.dumps(obj,indent=2,sort_keys=True)+'\n').encode()
    return evidence


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--record',action='store_true',help='write absent results once')
    args = cli.parse_args()
    compare(generate(args.work),args.record)
    print('Verified recorded-history comparisons')
