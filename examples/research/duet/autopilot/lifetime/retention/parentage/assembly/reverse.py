"""Revert observed alleles, testing input retention and action eligibility separately."""
import argparse
from itertools import product
import json
from pathlib import Path
from . import run as a

HERE,r,check=a.HERE,a.r,a.check


def readouts(pair):
    rows=r.decode(pair)
    genes,offsets=r.source.model(pair)
    output=[]
    for changed in (0,1):
        sparse=(0,)*len(rows)
        dense=list(sparse)
        branch=[]
        for i,(act,x,ordinary) in enumerate(a.tape(),1):
            scores,winner,unique=r.score(rows,sparse,ordinary)
            other=[val+96*sum(r.sign(h)*genes[j+2+k] for j,h in zip(offsets,dense,strict=True))
                   for k,val in enumerate(ordinary)]
            check(scores==other and sparse==tuple(dense),'implementations disagree')
            branch.append((sparse,tuple(scores),winner))
            value=78 if i==9 and changed else x
            sparse=r.update(rows,sparse,value)
            dense=r.source.e.next_hidden(genes,dense,value)
        output.append(branch)
    return output


def summary(trajectories):
    l,r_=trajectories
    def score(step):
        _,v,w=step
        runner=max(x for k,x in enumerate(v) if k!=w)
        return dict(winner=w,margin=v[w]-runner,rest=v[0],gather=v[5],
                    runners=[j for j,x in enumerate(v) if j!=w and x==runner])
    def first(condition):
        return next((i for i in range(1,306) if condition(i-1)),None)
    start=first(lambda k:l[k][2]!=a.tape()[k][0])
    between=first(lambda k:l[k][2]!=r_[k][2])
    return dict(first_wrong=start,first_between=between,
                choice21=[score(side[20]) for side in trajectories],
                terminal=[score(side[304]) for side in trajectories])


def restore(s,transition):
    j,=transition['changes']['positions']
    check(transition['changes']['widths'][0]==transition['changes']['widths'][1] and
          s[j+1]==transition['new'][j+1],'lost site')
    previous=transition['old'][j+1]
    check(int(s[j+1])-int(previous)==1,'historical increment')
    return s[:j+1]+previous+s[j+2:]


def reconstruct(archive):
    first=archive['hits'][0]
    target=next(z for z in archive['hits'] if z['uid']==a.UID)
    focal=tuple(target['strands'])
    reference=readouts(focal)
    shifted=[restore(s,t['last_transition']) for s,t in zip(focal,archive['links'],strict=True)]
    table=[]
    for i,j in product((0,1),repeat=2):
        pair=tuple((shifted if choice else focal)[k] for k,choice in enumerate((i,j)))
        trajectories=readouts(pair)
        check(all(x[0]==y[0] for l,r_ in zip(reference,trajectories,strict=True)
                  for x,y in zip(l,r_,strict=True)), 'readout altered recurrence')
        table.append(dict(undo29=i,undo17=j,code=a.evaluate(pair),**summary(trajectories)))
    earlier=tuple(first['strands'])
    other=readouts(earlier)
    left,right=r.decode(focal),r.decode(earlier)
    def same(k):
        return all(x[k]==y[k] for l,r_ in zip(reference,other,strict=True)
                   for x,y in zip(l,r_,strict=True))
    shared=dict(identical_sequence=a.canonical(focal)==a.canonical(earlier),
                recurrence=[x[:2] for x in left]==[y[:2] for y in right],
                motor=[x[2] for x in left]==[y[2] for y in right],
                states=same(0),scores=same(1),choices=same(2))
    return dict(reversions=table,earliest=dict(uid=first['uid'],**shared,**summary(other)))


def inheritance(archive,forms):
    target=forms[a.UID].pair
    entry=json.loads(a.n.m.first.native.old.SOURCE.read_bytes())['entry']
    first=archive['hits'][0]['uid']
    paths=tuple(a.chain(forms,2*first+i) for i in (0,1))
    markers=[]
    for i,link in enumerate(archive['links']):
        step=link['last_transition']
        markers.append((step['uid'],step['side']))
    def ancestry(path):
        return [label for label,key in enumerate(markers) if any((u,i)==key for u,i,s in path)]
    hits=[ancestry(path) for path in paths]
    counts=[0,0]
    people=[set(),set()]
    exact=[set(),set()]
    for uid,l,r_ in entry:
        for i,s in enumerate((l,r_)):
            for k,t in enumerate(target):
                if s==t:
                    exact[k].add(uid)
            for k in ancestry(a.chain(forms,2*uid+i)):
                counts[k]+=1
                people[k].add(uid)
    return dict(first_joint_inherited=hits,entry_copies=counts,
                carriers=[len(s) for s in people],both=len(people[0]&people[1]),
                exact=[len(s) for s in exact],exact_both=len(exact[0]&exact[1]))


def report(work):
    data,forms=a.report(work)
    check(a.aggregate(data)==json.loads((HERE/'summary.json').read_bytes()),'summary drift')
    return dict(**reconstruct(data),physical=inheritance(data,forms))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    observed=report(cli.parse_args().work)
    check(observed==json.loads((HERE/'reversions.json').read_bytes()),'reversion drift')
    print("Verified both ancestral changes, entry frequencies and four reversions.")
