"""Ask whether a one-edit duplicate separates real pasts at fixed native margins."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.access.decisions import residual as r
from examples.research.duet.experience.linkage.pivot.histories import analyze as pool
from examples.research.duet.experience.origin_link.trace import sign, require

q = r.q
FIELDS = 'proposals matched changed sign_split winner_split both'.split()


def dense(net,seq,t,pos,d,native):
    """Check all six values and recompute scores with the output weight split explicitly."""
    wires,motors = net
    matrix = [[s]+[dict(edges).get(i,0) for i in range(5)] for s,edges in wires]
    matrix.append(matrix[t].copy())
    if pos<=5:
        matrix[-1][pos] = sign(matrix[-1][pos]+d)
    h = [0]*6
    for balance in reversed(seq):
        x = [balance]+h[:5]
        h = [min(1023,max(-1023,sum(a*b for a,b in zip(row,x,strict=True)))) for row in matrix]
    score = list(native)
    for k in q.ACTIONS:
        weights = [m[k] for m in motors]
        half = int(weights[t]/2)
        weights[t] -= half
        weights.append(half+(d if pos==6+k else 0))
        score[k] += 96*sum(sign(a)*b for a,b in zip(h,weights,strict=True))
    return tuple(map(sign,h)),score.index(max(score))


@lru_cache(None)
def hidden(wires,seq):
    return tuple(map(sign,r.s.replay(wires,seq)))


def worked(net,native):
    wires,motors = net
    values = []
    for c in (36,29):
        history = (34,28,c)
        revised = r.expand(wires,1,[0,0,1,0,0,0])
        h = r.s.replay(revised,history)
        require(h[1]==34-28 and h[2]==28-c and h[-1]==34-c,'worked example')
        state,choice = dense(net,history,1,2,1,native)
        require(tuple(map(sign,h))==state,'dense state')
        baseline = r.s.scores(r.s.contributions(net,history,'joint'))
        before = [b+n for b,n in zip(baseline,native,strict=True)]
        after = [b+96*r.change(u,state[1],state[-1],0)
                 for b,u in zip(before,motors[1],strict=True)]
        require(before.index(max(before))==6 and after.index(max(after))==choice,'worked scores')
        values.append([*history,*h,before[5],before[6],after[5],after[6],choice])
    return q.encode('A B C h0 h1 h2 h3 h4 twin gather attack gather_new attack_new choice'.split(),values)


def analyze(folder):
    archive = pool.read_pools(folder,pool.inputs.selected(pool.inputs.CASES))[0]
    margin = {(v['field'],v['comparison']):tuple(map(int,v['native'].split()))
              for v in q.read(HERE/'native.csv')}
    groups = {}
    totals = {'input':Counter(),'motor':Counter()}
    raw,examples,ids = [],[],{}
    focus = None
    for row in q.read(q.revisit.HERE/'choices.csv'):
        net = wires,motors = r.s.circuit(r.pair(row))
        if len(wires)==6:
            continue
        seq = tuple(map(int,row['history'].split()))
        native = margin[row['field'],row['comparison']]
        key = net,seq,native
        group = groups.setdefault(key,len(groups)+1)
        if len(seq) not in ids:
            ids[len(seq)] = pool.project(archive,len(seq))
        data = ids[len(seq)]
        original = hidden(wires,seq)
        same = sorted(x for x in data if x[0]==seq[0] and x!=seq and hidden(wires,x)==original)
        prior = int(row['action'])
        base = tuple(u+v for u,v in zip(native,map(int,row['scores'].split()),strict=True))
        require(base.index(max(base))==prior and len(wires)==5,'original')
        if row['field']=='4082144908' and row['comparison']=='ordinary_local' and prior==6:
            require(seq==(34,28,36) and (34,28,29) in same and row['uid']=='171456','example inputs')
            focus = worked(net,native)
        counts = {k:Counter() for k in totals}
        for v,_,t,pos,d in q.proposals(row,'relative'):
            kind = 'input' if pos<=5 else 'motor'
            extra = r.expand(wires,t,[d if i==pos else 0 for i in range(6)])
            def winner(y):
                return max(q.ACTIONS,key=lambda k:base[k]+96*r.change(
                    motors[t][k],original[t],y,d if pos==6+k else 0))
            y0 = hidden(extra,seq)[-1]
            choice = winner(y0)
            if pos<=5:
                require(choice==max(q.ACTIONS,key=lambda k:v[k]+native[k]),'original edit')
            sign_diff = split = False
            for alt in same:
                y = hidden(extra,alt)[-1]
                sign_diff |= y!=y0
                if winner(y)!=choice:
                    split = True
                    for x,bit in ((seq,y0),(alt,y)):
                        require(dense(net,x,t,pos,d,native)==(original+(bit,),winner(bit)),'dense')
                    examples.append([*[row[k] for k in q.KEYS],group,t,pos,d,choice,
                                     ' '.join(map(str,alt)),*data[alt],winner(y)])
                    break
            require(kind=='input' or not sign_diff,'new distinction from identical sign')
            counts[kind].update(proposals=1,matched=bool(same),changed=choice!=prior,
                                sign_split=sign_diff,winner_split=split,both=split and choice!=prior)
        for k,c in counts.items():
            totals[k].update(c)
            raw.append([*[row[j] for j in q.KEYS],group,k,len(same),*[c[j] for j in FIELDS]])
    require(len(raw)==72 and [c['changed'] for c in totals.values()]==[202,230],'eligible coverage')
    print(len(groups),'distinct expressed inputs')
    print(totals)
    require(focus,'missing worked example')
    return {'worked.csv':focus,'past.csv':q.encode(q.KEYS+['group','route','matches']+FIELDS,raw),
            'past_examples.csv':q.encode(q.KEYS+'group unit position delta edited other count seed agent alternative'.split(),examples)}


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    cli.add_argument('--data',type=Path,default=pool.inputs.DATA)
    args = cli.parse_args()
    for name,payload in analyze(args.data).items():
        if args.record:
            with (HERE/name).open('xb') as f:
                f.write(payload)
        require(payload==(HERE/name).read_bytes(),name)
