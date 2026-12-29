"""Post hoc upper bound for every deterministic two-pair policy on these returns.

Allow a fresh action map at each tick for a fixed common cue string. Earlier
actions control which rises are earned. The search tracks the set of attainable
tuples of two-bit observations across the four hidden worlds. No population is
trained, searched or selected with this bound.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import tempfile

from . import scalar as s


@lru_cache(maxsize=None)
def attainable(block, incoming):
    # At a block boundary a previous signed rise, followed by a blank zero.
    # Give each world arbitrary incoming information in that one bit. This
    # relaxation drops all constraints from earlier blocks. At birth none.
    if not block:
        return frozenset(product((0,2) if incoming else (0,),repeat=4))
    # World order is before-gap food sign crossed with effect of the next gap.
    pay=(-1,-1,1,1)
    out=set()
    for previous in attainable(block[:-1],incoming):
        for table in range(16):
            # Two past cues and the current cue are common across all worlds.
            # A fresh mapping from the four possible past rise pairs to act
            # or rest therefore covers every allowed policy at this step.
            now=[]
            for history,sign in zip(previous,pay,strict=True):
                gather=(table >> history)&1
                rise=int(gather and sign==block[-1])
                now.append(2*(history%2)+rise)
            out.add(tuple(now))
    return frozenset(out)


@lru_cache(maxsize=None)
def optimum(block,incoming):
    # At the return only the final signed rise survives the blank. Enumerate
    # every deterministic action function of this bit for either new cue.
    best=[]
    for cue in (1,-1):
        wanted=tuple(int(cue==sign) for sign in (-1,1,1,-1))
        best.append(max(sum(response[h%2]==goal for h,goal in zip(state,wanted,strict=True))
                        for state in attainable(block,incoming)
                        for response in product((0,1),repeat=2)))
    s.require(best[0]==best[1],'query polarity')
    return best[0]


def exhaustive():
    """Independent finite search on all block strings and both start conditions."""
    counts=Counter()
    for n in (2,4,6,8):
        for block in product((-1,1),repeat=n):
            for incoming in (False,True):
                value=optimum(block,incoming)
                bonus=incoming and block[0]==block[-1] and (-block[-1],-block[-1]) not in zip(block,block[1:])
                s.require(value==2+bonus,'local optimum disagrees with bound')
                if all(block[i]!=block[i+1] for i in range(0,n,2)):
                    s.require(value==2,'balanced block exceeds chance')
                counts[('later' if incoming else 'first')+str(value)]+=1
    return dict(counts)


def caps_for(paths):
    # Reindex each quartet by paying sign either side of the gap. This
    # checks the required crossing even at switches, with no rule assumption.
    out=Counter()
    for idx in range(0,len(paths),4):
        blocks=[[]]
        for rows in zip(*paths[idx:idx+4],strict=True):
            cue=rows[0][0]
            s.require(all(row[0]==cue for row in rows),'unequal cue histories')
            if cue:
                signs=tuple(cue if row[1] else -cue for row in rows)
                if blocks[-1]:
                    s.require(signs==blocks[-1][-1][1],'mid-block flip')
                blocks[-1].append((cue,signs))
            else:
                blocks.append([])
        for gap,(past,future) in enumerate(zip(blocks,blocks[1:])):
            s.require(set(zip(past[-1][1],future[0][1],strict=True))==set(product((-1,1),repeat=2)),
                      'uncrossed gap')
            value=optimum(tuple(c for c,_ in past),gap>0)
            out['hit'+str(gap//16)]+=value
            if gap%16>=8:
                out['late'+str(gap//16)]+=value
    s.require(dict(out)==s.recent_caps(paths),'aggregate upper bound')
    return dict(out)


def study(exe,study_name,seed):
    original=json.loads((s.score.HERE/(study_name+'.json')).read_bytes())
    cohorts=original['groups']
    tables={}
    for group in cohorts.values():
        for key in group['qualified'].values():
            active,code=key.split('-')
            tables[key]=s.rivals.evolved(int(code,16),bool(int(active)))
    all_scores={}
    caps={}
    for schedule in s.SCHEDULES:
        cases=s.generate(seed,schedule,'change')
        caps[schedule]=caps_for(cases)
        measured,refs,digest=s.score.evaluate(exe,cases,tables)
        s.require(digest==original['hashes'][schedule] and refs==original['controls'][schedule],
                  'trial drift')
        for record in measured.values():
            s.require(s.threshold(record,refs)['passed'],'reported qualifier failed')
        all_scores[schedule]=measured
    groups={}
    for label,group in cohorts.items():
        # Keep duplicate genomes from separate colony draws. Do not remove
        # empty colonies from the denominator or include paired-only genomes.
        draws=list(group['qualified'].values())
        margins=[]
        for schedule in s.SCHEDULES:
            aggregate=Counter()
            for key in draws:
                aggregate.update(all_scores[schedule][key]['full'])
            s.require(dict(aggregate)==group[schedule]['hits']['full'],'aggregate disagreement')
        for key in draws:
            margins.append(min(all_scores[schedule][key]['full']['hit'+p]-caps[schedule]['hit'+p]
                               for schedule in s.SCHEDULES for p in ('1','2')))
        groups[label]=dict(assigned=group['assigned'],drawn=group['occupied'],qualified=len(draws),
                           above_bound=sum(v>0 for v in margins),above_by_10pp=sum(v>=103 for v in margins),
                           least_margin=min(margins,default=None))
    return dict(caps=caps,groups=groups)


def report():
    result=dict(local_optima=exhaustive())
    with tempfile.TemporaryDirectory() as work:
        exe=s.score.build(Path(work))
        for name,seed in zip(('discovery','confirmation'),s.SEEDS,strict=True):
            result[name]=study(exe,name,seed)
    return result


if __name__=='__main__':
    print(json.dumps(report(),indent=2,sort_keys=True))
