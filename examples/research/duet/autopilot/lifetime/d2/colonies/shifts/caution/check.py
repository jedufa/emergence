"""Cross-check a small matched panel on the trial driver and a scalar history replay."""
from collections import Counter
import json
from pathlib import Path
import tempfile

from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.trials import score
from . import panel as p


def pending_table(start):
    """Synthesize the three-bit table, relabeling its start state to zero."""
    def row(physical,cue):
        state=physical^start
        sign,mode=2*(state%2)-1,(state//2)%2
        if not cue:
            after=(state|4)^mode^start
            return 0,after,after
        if cue!=sign:
            return 0,physical,physical
        high=(state%4)^start
        return 1,high^1^(2 if state>=4 else 0),high
    return tuple(tuple(row(k,c) for c in (-1,0,1)) for k in range(8))


def trial_input(events,sign,mode):
    """Reconstruct the primary-rate food separately from the panel encoding."""
    tape=[]
    gap=-1
    resume=False
    for cue,value,coin in events:
        if not cue:
            gap+=1
            mode=(mode+int(value==0))%2
            sign*=(-1)**mode
        else:
            sign*=(-1)**int(value==0)
        tape.append((cue,int(cue==sign),0,coin,gap if resume else -1))
        resume=cue==0
    return tuple(tape)


def compare_trials(exe,events,worlds,rows):
    tables={f'custom{i}':pending_table(i) for i in range(8)}
    cases=[trial_input(e,*initial) for e in events for initial in p.STARTS]
    # Check every byte of the physical inputs against the second generator.
    joined=[path for tape in worlds for path in tape]
    for path,tape in zip(joined,cases,strict=True):
        expected=bytes((99+c+(1 if good else 0)-1 if c else 101+coin)
                       for c,good,_,coin,_ in tape)
        p.require(expected==path,'scheduled food')
    outcomes,refs,digest=score.evaluate(exe,cases,tables)
    families={'switch':[refs['update'+str(i)] for i in range(4)],
              'parity':[refs['odd'+str(i)] for i in range(4)],
              'pending':[outcomes['custom'+str(i)]['full'] for i in range(4)],
              'ready':[outcomes['custom'+str(i)]['full'] for i in range(4,8)]}
    families.update({k:[refs[k]] for k in p.FIXED})
    for key,results in families.items():
        total=Counter()
        for v in results:
            total.update(v)
        metrics=dict(survived=total['survived'],ticks=total['alive'],right=total['right'],
                     seen=total['seen'],meals=total['costs']-total['alive'],losses=total['losses'],
                     net8=total['net']*8,hit=sum(total['hit'+str(i)] for i in range(3)),
                     returns=sum(total['return'+str(i)] for i in range(3)))
        for k,want in metrics.items():
            p.require(want==sum(s[key][k] for s in rows),f'original trial driver {key} {k}')
    return digest


def replay(tape,start,fee=0,intervene=None):
    """Use a count since the last meal instead of the pending bit."""
    preferred,reverse=start
    gaps=0
    food_seen=False
    energy=64*8
    counts=Counter()
    first={}
    payments=[]
    for i,(cue,pays,_,_,marker) in enumerate(tape):
        eat=cue==preferred
        right=eat==pays
        counts['ticks']+=1
        counts['seen']+=bool(cue)
        counts['right']+=bool(cue) and right
        counts['returns']+=marker>=0
        counts['hit']+=marker>=0 and right
        counts['meals']+=eat
        counts['losses']+=eat and not pays
        debit=(6 if pays else -10) if eat else -1
        payments.append(debit)
        energy+=debit*8-fee
        if energy<=0:
            break
        if not cue:
            if reverse:
                preferred=-preferred
            gaps+=1
        elif eat:
            if debit<0:
                kind=('odd' if gaps%2 else 'even') if gaps else ('fed' if food_seen else 'initial')
                first.setdefault(kind,i)
                counts[kind]+=1
                preferred=-preferred
                if bool(gaps)!=(i==intervene):
                    counts['changes']+=1
                    reverse=not reverse
            gaps=0
            food_seen=True
    counts['survived']+=energy>0
    counts['net8']+=energy-512
    return counts,first,payments


def effect_counts(tape,start,stats,first,payments):
    """Actually rerun the altered history from birth, including terminal payment."""
    results={kind:Counter(eligible=stats[kind]) for kind in p.KINDS}
    for kind,i in first.items():
        item=results[kind]
        item['first']+=1
        j=next((k for k in range(i+1,len(tape)) if tape[k][-1]>=0),None)
        if j is None:
            item['no_gap']+=1
            continue
        _,_,altered=replay(tape,start,intervene=i)
        p.require(payments[:j]==altered[:j],'intervention changed an earlier payment')
        if j>=len(payments):
            item['died']+=1
        else:
            delta=payments[j]-altered[j]
            p.require(abs(delta) in (7,9),'counterfactual payment')
            item[('plus' if delta>0 else 'minus')+str(abs(delta))]+=1
    return results


def compare_paths(events,rows,effects):
    counts={kind:Counter() for kind in p.KINDS}
    lives=0
    for tape,row in zip(events,rows,strict=True):
        totals=[Counter(),Counter()]
        for actual in p.STARTS:
            path=trial_input(tape,*actual)
            for start in p.STARTS:
                lives+=1
                stats,first,payments=replay(path,start)
                totals[0].update(stats)
                totals[1].update(replay(path,start,fee=1)[0])
                for k,v in effect_counts(path,start,stats,first,payments).items():
                    counts[k].update(v)
        for key,t in zip(('pending','pending_paid'),totals,strict=True):
            p.require(row[key]=={f:t[f] for f in p.FIELDS},'pending replay')
    for kind in p.KINDS:
        p.require(effects[kind]=={f:counts[kind][f] for f in p.EFFECT},'counterfactual totals')
    return lives


def sample(exe,trial,seed):
    events=list(p.schedules(seed,16))
    worlds=[p.quartet(e,*p.PRIMARY) for e in events]
    rows,effects,hashes=p.run(exe,worlds)
    digest=compare_trials(trial,events,worlds,rows)
    count=compare_paths(events,rows,effects)
    return dict(seed=seed,trial=digest,assay=hashes,matched_pending_per_fee=count,
                first_losses=effects)


def report():
    with tempfile.TemporaryDirectory() as work:
        folder=Path(work)
        nested=folder/'trial'
        nested.mkdir()
        exe,trial=p.build(folder),score.build(nested)
        return [sample(exe,trial,seed) for seed in p.SEEDS]


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,indent=2))
