"""Replays with feedback and history interventions. No selection on the replays."""
import argparse
from random import Random
from . import report as r, assay as a
from ..exceptions.assay import live, TREATMENTS


def alternatives():
    """Both initial preferences, threshold counters and two-loss reflexes."""
    for sign in a.SIGNS:
        for mode, threshold in [('immediate',1),('two_losses',2),('strength',2),
                                ('strength',3),('strength',4),('fixed',1)]:
            # At strength threshold a loss retracts confidence, retaining the sign.
            t = []
            for side in (sign,2-sign):
                for i in range(threshold):
                    at = len(t)
                    flip = threshold if side == sign else 0
                    start = at-i
                    if mode == 'two_losses':
                        lose, win = (at+1 if i == 0 else flip), start
                    elif mode == 'strength':
                        lose = start if i == threshold-1 else flip
                        win = min(at+1,start+threshold-1)
                    elif mode == 'immediate':
                        lose, win = flip, at
                    else:
                        lose = win = at
                    t.append(tuple((1,lose,win) if k == side else (0,at,at) for k in range(3)))
            yield f'{mode}_{threshold}_{sign-1}', t
    yield 'take_signed', [((1,0,0),(0,0,0),(1,0,0))]
    yield 'refuse', [((0,0,0),)*3]


def decoy(lives,seed):
    coin = Random(seed).randrange
    return tuple(tuple((k-1, good, bool(coin(2)) if k != 1 else False, False)
                       for k,good in life) for life in lives)


def run(repeat=False,write=False):
    root, ids, lives = r.batch(repeat)
    raw = r.ledger.read(root/'ledger',ids)
    test = decoy(lives, 9440026+int(repeat))
    rivals = {name:a.play(t,lives)[:2] for name,t in alternatives()}
    high = max(v[0] for v in rivals.values())
    result = dict(adaptive_and_simple=rivals, best=high)
    for j,name in enumerate(r.ARMS):
        pool = []
        for i in ids:
            code = raw[i,j]['code']
            if code == '-':
                continue
            t = a.archive.machine(code, True)
            row = {treat:sum(live(t, life, treat)[0] for life in test)
                   for treat in TREATMENTS}
            a.check(row['full'] == row['sham'] == a.play(t,lives)[0], 'sham')
            row['best'] = high
            pool.append(row)
        result[name] = dict(occupied=len(pool),
                            totals={k:sum(d[k] for d in pool) for k in (*TREATMENTS,'best')},
                            advantage={k:r.compare([d['full']-d[k] for d in pool])
                                       for k in (*TREATMENTS[1:],'best')})
    r.save(root/'controls.json',result,write)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    run(args.repeat,args.write)
