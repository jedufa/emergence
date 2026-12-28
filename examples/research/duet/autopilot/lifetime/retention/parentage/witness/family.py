"""Reconstruct the archived tick's mating and settlement from its occupied sites."""
from dataclasses import dataclass, replace

from .native import CHOICE, TICK, UID, check


@dataclass(frozen=True)
class Resident:
    slot: int
    uid: int
    site: int
    act: int
    energy: int
    trait: int
    partner: int


def neighbors(site):
    y,x = divmod(site,32)
    return {(y+dy)%32*32+(x+dx)%32 for dx,dy in ((0,-1),(1,0),(0,1),(-1,0))}


def settle(people,first):
    """Match all residents simultaneously, then award sites and free slots."""
    locations = {p.site:i for i,p in people.items()}
    slots = {p.slot for p in people.values()}
    check(len(locations)==len(slots)==len(people) and
          all(0<=p.slot<512 and 0<=p.site<1024 and p.energy>0 for p in people.values()),'census')
    eligible = {i for i,p in people.items() if p.act==0 and p.energy>=60}
    wishes = {}
    for i,p in people.items():
        others = [locations[s] for s in neighbors(p.site) if s in locations]
        wishes[i] = min((j for j in others if j in eligible and
                         (p.trait<0)!=(people[j].trait<0)),default=0) if i in eligible else 0
    plans = []
    winners = {}
    for i in sorted(eligible):
        j = wishes[i]
        if j<=i or wishes[j]!=i:
            continue
        sites = sorted((neighbors(people[i].site)|neighbors(people[j].site))-locations.keys())
        plans.append(dict(parents=[i,j],sites=sites))
        if sites:
            winners.setdefault(sites[0],(i,j))
    # Leaders were visited in ascending identity order. The first claim
    # wins each site, and that same order receives the unused slots.
    orders = sorted((i,j,s) for s,(i,j) in winners.items())
    balances = {i:[p.slot,p.site,p.energy] for i,p in people.items()}
    free = sorted(set(range(512))-slots)
    births = []
    for child,(slot,(i,j,site)) in enumerate(zip(free,orders),first):
        births.append((TICK,slot,child,i,j))
        check(child not in balances,'new child')
        for parent in (i,j):
            balances[parent][2] -= 15
        balances[child] = [slot,site,30]
    check(sum(v[2] for v in balances.values())==sum(p.energy for p in people.values()),'settlement')
    return wishes,plans,births,balances


def load(work):
    groups = {k:[] for k in ('F','H','P','E')}
    for line in (work/'family.txt').read_text().splitlines():
        key,*xs = line.split()
        groups[key].append(tuple(map(int,xs)))
    (focal,), (header,) = groups['F'],groups['H']
    check(header[:4]==(TICK,32,512,60),'settlement rule')
    people = {i:Resident(slot,i,*fields) for slot,i,*fields in groups['P']}
    observed = {i:[slot,site,energy] for slot,i,site,energy in groups['E']}
    check(len(people)==len(groups['P']) and len(observed)==len(groups['E']),'duplicate resident')
    return focal,header[-1],people,observed


def analyze(work,archive,trace,previous):
    focal,first,people,observed = load(work)
    tick,slot,site,energy,ready,stock,rate,bad,health,age,longevity = focal
    old = people[UID]
    check((tick,slot,site,ready,age)==(TICK,old.slot,old.site,old.energy,CHOICE)
          and energy==ready==trace[-2].reading and health>0 and age<=384+(abs(longevity)&127)
          and old.act==0 and bad in (0,1), 'focal survival')
    wishes,plans,births,paid = settle(people,first)
    check(wishes=={i:p.partner for i,p in people.items()} and paid==observed,
          'native partners or settlement')
    own,*events = [tuple(map(int,x.split())) for x in (work/'births.txt').read_bytes().splitlines()]
    check(own[:3]==(TICK-CHOICE,slot,UID) and sorted(births)==sorted(events), 'native births')
    for t,j,i,p,q in [own,*events]:
        check((p,q)==tuple(u//2 for u in archive['donors'][i-archive['first_child']]), 'donation')
    children = [i for t,j,i,p,q in births if UID in (p,q)]
    check(children==[previous['child']] and paid[UID][2]==trace[-1].reading,'recorded family')

    # Rest and gather both stay put. After movement and combat only
    # this actor's intake, action and mating eligibility differ here.
    uptake = min(stock,4+(abs(rate)&3))*(-1 if bad else 1)
    alternative = energy-1+uptake
    check(alternative>0 and previous['alt']==5, 'stationary survival')
    modified = dict(people)
    modified[UID] = replace(old,act=5,energy=alternative)
    other,plans2,siblings,paid2 = settle(modified,first)
    check(not any(UID in e[3:] for e in siblings) and paid2[UID][2]==alternative,
          'gather eligibility')
    reference = tuple(previous[k] for k in ('ready','intake','balance','harvest','births','others',
                                            'alive','lives','shadow'))
    check(reference==(ready,0,alternative,uptake,len(births),len(siblings),1,1,0),'prior physical copy')
    return dict(residents=len(people), mutual=len(plans), births=len(births),
                alternative_births=len(siblings), other_preferences_changed=sum(
                    wishes[i]!=other[i] for i in wishes if i not in (UID,wishes[UID])),
                balance_difference=alternative-paid[UID][2])
