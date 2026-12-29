"""Reachability and matched-delay transfer, with the three readouts frozen."""
import argparse
from collections import Counter, deque
import json

from . import select as s


def lift(b):
    a,t = divmod(b,256)
    x = y = 0
    for i, j in enumerate((0,2,3,5)):
        x |= ((a >> i) & 1) << j
        y |= ((t >> (2*i)) & 3) << (2*j)
    return 4096*x+y


def reach(scores, top, flat):
    nxt = dict.fromkeys(top)
    todo = deque(top)
    while todo:
        v = todo.popleft()
        for i in range(18):
            u = v ^ (1 << i)
            if u not in nxt and (i < 12 or s.monotone(u >> 12)):
                if scores[u] < scores[v] or (flat and scores[u] == scores[v]):
                    nxt[u] = v
                    todo.append(u)
    old = json.loads((s.HERE.parent/'bit'/'selected.json').read_text())['full']
    def route(u):
        result = []
        if u in nxt:
            while u is not None:
                result.append([u//4096,u%4096,scores[u]])
                u = nxt[u]
        return result
    lifted = [lift(b) for b in range(4096)]
    allowed = [x for x in lifted if s.monotone(x//4096)]
    return dict(reachable=len(nxt), allowed_lifts=len(allowed),
                reachable_lifts=sum(u in nxt for u in allowed),
                from_binary=route(lift(old['A']*256+old['T'])), blank=route(0))


def preserves(code):
    a,t = divmod(code,4096)
    return all((a >> i) & 1 == 0 and ((t >> (2*i)) & 1) == state
               for state,i in enumerate((1,4)))


def transfer(freeze, gap):
    rows = list(s.cases(False,gap))
    out = {}
    for key, spec in [*freeze.items(), ('reset',freeze['full'])]:
        total = Counter()
        for row in rows:
            total.update(s.play(spec['A'],spec['T'],row,key=='reset'))
        s.require(total['blanks'] == 3*len(rows)*gap, 'interruption count')
        out[key] = dict(total)
    # First post-pause responses are paired within the same schedule,
    # including subsequent pauses where state may already have diverged.
    if gap:
        full = freeze['full']
        def firsts(row, reset):
            a,t = full['A'],full['T']
            bit = 0
            seq = []
            for j,x in enumerate(row):
                first = j > 0 and x != 2 and row[j-1] == 2
                if first and reset:
                    bit = 0
                k = bit*3+x//2
                choose = a >> k & 1
                if first:
                    seq.append(choose == x % 2)
                bit = t >> (2*k + choose*(x%2)) & 1
            return seq
        paired = Counter((x,y) for row in rows for x,y in
                         zip(firsts(row,False),firsts(row,True),strict=True))
        s.require(sum(paired.values()) == 3*len(rows) and
                  paired[True,False]+paired[True,True] == out['full']['post'] and
                  paired[False,True]+paired[True,True] == out['reset']['post'], 'firsts')
        out['effect_of_reset'] = dict(better=paired[False,True], worse=paired[True,False],
                                      same=paired[False,False]+paired[True,True])
    return out


def evaluate():
    scores,digest = s.tables()
    freeze,winners,top = s.select(scores)
    s.require(freeze == json.loads((s.HERE/'selected.json').read_text()), 'rule drift')
    # Hold the signs fixed, including in the uninterrupted control.
    gaps = (0,1,4,12,32,64)
    clean = list(s.cases(False,0))
    for gap in gaps:
        s.require(clean == [[x for x in row if x != 2] for row in s.cases(False,gap)],
                  'common signs')
    return dict(training_ticks=sum(map(len,s.cases())), ledger_sha256=digest, winners=winners,
                full_optima=[list(divmod(c,4096)) for c in top],
                preserve_both=sum(map(preserves,top)),
                strict=reach(scores,top,False), neutral_allowed=reach(scores,top,True),
                scheduled_signs=sum(map(len,clean)), post_per_positive_gap=3*len(clean),
                transfer={str(g):transfer(freeze,g) for g in gaps})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    out = evaluate()
    text = json.dumps(out,indent=2)+'\n'
    path = s.HERE/'results.json'
    if args.record:
        with path.open('x') as stream:
            stream.write(text)
    s.require(path.read_text() == text, 'result drift')
    print(out['preserve_both'],out['strict'],out['neutral_allowed'])
    for k,data in out['transfer'].items():
        print(k,[(data[n]['net'],data[n]['correct'],data[n]['post']) for n in
                 ('full','additive','one_step','reset')],data.get('effect_of_reset'))


if __name__ == '__main__':
    main()
