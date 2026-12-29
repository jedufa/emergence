"""Information benchmark for complete T1 packets without death or competition."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import json

PRIORS=(F(1,4),F(1,2),F(3,4))


def require(ok,why):
    if not ok:
        raise ValueError(why)


def orders():
    """Every distinguishable packet order has the same multiplicity."""
    for middle in combinations(range(8),4):
        for good in combinations(sorted(set(range(8))-set(middle)),2):
            yield tuple(0 if i in middle else (1 if i in good else -1) for i in range(8))


def first(p,j):
    """Payment and middle hits with perfect exploitation after sampling.

    j ranges from 1 to 4, or 0 for never. Extremes always contribute ten
    net units. With no sample, all four middle rests cost four.
    """
    require(0<=j<=4 and 0<=p<=1,'sampling choice')
    base=6,4*(1-p)
    if not j:
        return base
    return base[0]+7*(5-j)*p-9*(1-p),p+(4-j)+(j-1)*(1-p)


def optimal(order,p):
    """Give the observer the complete cue order. It may act on every offer.

    Independent Bellman recursion. Optimize energy and total hits separately,
    then require their optimal actions to coincide at the two study hazards.
    A rest has the same observation under either hidden sign.
    """
    @lru_cache(maxsize=None)
    def remaining(i,belief):
        if i==len(order):
            return 0,0
        cue=order[i]
        good=belief if not cue else F(cue>0)
        options=[]
        for eat in (False,True):
            energy=hits=F(0)
            for pays,mass in ((False,1-good),(True,good)):
                if not mass:
                    continue
                new=F(pays) if eat and not cue else belief
                value,correct=remaining(i+1,new)
                charge=(6 if pays else -10) if eat else -1
                energy+=mass*(charge+value)
                hits+=mass*(int(pays==eat)+correct)
            options.append((energy,hits))
        # Test uniqueness at known cues and the first unknown middle.
        # With fewer chances remaining after a skipped test, the two
        # objectives can disagree. Maximize them separately even there.
        if good in (0,1) or i==order.index(0):
            action=int(bool(good))
            require(all(a>b for a,b in zip(options[action],options[1-action],strict=True)),
                    'unexpected optimum')
        return tuple(max(x) for x in zip(*options,strict=True))
    return remaining(0,p)


def action_pairs():
    """Enumerate all four-decision trees on earned rise observations.

    Hold order, prior public history and any independent random tape fixed.
    Only previous middle rises can differ between the two hidden worlds.
    Even a policy with an external clock is covered for that fixed packet.
    """
    pairs=set()
    for tree in range(1<<15):
        paths=[]
        for paid in (0,1):
            node=1
            actions=[]
            for _ in range(4):
                take=tree>>(node-1)&1
                actions.append(take)
                node=2*node+take*paid
            paths.append(tuple(actions))
        pairs.add(tuple(paths))
    return pairs


def check_regret(p,pairs):
    """Match both regret decompositions for all attainable action pairs."""
    best_net,best_hits=first(p,1)
    for bad,good in pairs:
        j=(bad.index(1)+1) if any(bad) else 0
        require(j==((good.index(1)+1) if any(good) else 0),'premature information')
        net=6-9*(1-p)*sum(bad)+7*p*sum(good)
        hits=(1-p)*(4-sum(bad))+p*sum(good)
        extra=(1-p)*sum(bad[j:]) if j else 0
        missed=p*(4-j-sum(good[j:])) if j else 0
        value,score=first(p,j)
        require(net==value-9*extra-7*missed and hits==score-extra-missed,'regret identity')
        perfect=bad==(1,0,0,0) and good==(1,1,1,1)
        require(net<=best_net and hits<=best_hits and (net==best_net)==perfect
                and (hits==best_hits)==perfect,'unexpected tie')


def diagnostic():
    packets=list(orders())
    require(len(packets)==len(set(packets))==420,'packet enumeration')
    values={}
    pairs=action_pairs()
    require(len(pairs)==86,'decision-tree count')
    for p in PRIORS:
        check_regret(p,pairs)
        steps=[first(p,j) for j in (1,2,3,4,0)]
        energy,correct=steps[0]
        for order in packets:
            require(optimal(order,p)==(energy,correct+4),'conditional bound')
        values[str(p)]=dict(net_and_middle_hits=steps)
    # With a fair initial sign both symmetric Markov laws remain balanced.
    for q in (F(1,4),F(1,2)):
        for y in range(2):
            require(first(q,1)[y]+first(1-q,1)[y]==2*first(F(1,2),1)[y],'oracle balance')
    # Forced consecutive-run event. It cannot overlap the next event.
    begins={x for x in packets if x[0]==0}
    ends={x for x in packets if not any(x[-4:])}
    require(not begins&ends,'event windows overlap')
    prob=F(len(begins)*len(ends),2*len(packets)**2)
    require(prob==F(1,280),'event probability')
    gaps={}
    for q in (F(1,2),F(1,4)):
        loss=[]
        for column in (0,1):
            alternatives=[first(p,1)[column]-first(p,j)[column]
                          for p in (q,1-q) for j in (0,2,3,4)]
            # Gathering on a known bad middle loses nine and one hit.
            loss.append(min(*alternatives,9 if column==0 else 1))
        gaps[str(q)]=dict(energy=prob*loss[0],middle_hits=prob*loss[1])
    return dict(orders=len(packets),priors=values,forced_pair=prob,three_state_shortfall=gaps,
                action_pairs=len(pairs),decision_trees=1<<15)


if __name__=='__main__':
    print(json.dumps(diagnostic(),indent=2,sort_keys=True,default=str))
