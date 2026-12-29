"""Competing cue tasks. External rules never enter the action or update table."""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile

from ..bit.ledger import below, draws, require

HERE = Path(__file__).resolve().parent
REGIMES = ('packets','mixed','blocks','transposed','parity')


def shuffle(stream, items):
    out = list(items)
    for k in range(len(out)-1,0,-1):
        j = below(stream,k+1)
        out[j],out[k] = out[k],out[j]
    return out


def mapping(symbol,regime):
    first,second = divmod(symbol,2)
    if regime == 'transposed':
        return second, first
    if regime == 'parity':
        return first ^ second, second
    return first,second


def schedules(regime):
    train = regime == 'train'
    require(train or regime in REGIMES,'regime')
    count = 40 if train else 48
    for seed in range(8 if train else 128):
        stream = draws('router-'+regime,seed)
        def size():
            if train:
                return 12+below(stream,5)
            return 12+below(stream,8) if regime == 'mixed' else 16
        limits = [(size(),size()) for _ in range(2)]
        if regime == 'mixed':
            symbols = [2*x+below(stream,2) for x in shuffle(stream,[0,1]*count)]
        elif regime == 'blocks':
            start = below(stream,2)
            symbols = [2*((i+start)%2)+x for i in range(12)
                       for x in shuffle(stream,[0,1]*4)]
        else:
            symbols = [x for _ in range(count//2) for x in shuffle(stream,range(4))]
        for orientation in range(4):
            visits = [0,0]
            series = []
            for x in symbols:
                context,signal = mapping(x,regime)
                a,b = limits[context]
                j = visits[context]
                phase = int(j>=a)+int(j>=a+b)
                good = int(signal == ((orientation>>context & 1) ^ (phase&1)))
                series.append((x,good,context,phase))
                visits[context] += 1
            require(visits==[count,count],'imbalanced visits')
            yield series


def training_text():
    return ''.join(' '.join(str(2*x+g) for x,g,_,_ in row)+'\n' for row in schedules('train'))


def score(route,a,t,row):
    states = [0,0]
    net = 0
    for x,good,_,_ in row:
        where = (route >> x) & 1
        i = 4*states[where]+x
        eat = (a >> i) & 1
        delta = -1-eat+eat*(6 if good else -6)
        net += delta
        states[where] = (t >> (2*i+int(delta>0))) & 1
    return net


def repeat():
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/'search'
        subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',
                        HERE/'search.cpp','-o',exe],check=True)
        return subprocess.check_output([exe,'0','8'],text=True,input=training_text())


def verify(text):
    lines = text.splitlines()
    require(len(lines)==8,'route count')
    result = []
    train = list(schedules('train'))
    for i,line in enumerate(lines):
        route,net,a,t,local,raw,checksum = map(int,line.split())
        require(route == i and 0<=a<256 and 0<=t<65536 and
                0<local<=6**8 and local<=raw<=2**24,'route receipt')
        require(all((a >> k & 1) or not (t >> (2*k+1) & 1) for k in range(8)),
                'noncanonical encoding')
        for r in (route,15-route):
            require(sum(score(r,a,t,row) for row in train)==net,'scalar training drift')
        result.append(dict(route=route,A=a,T=t,net=net,specifications_tied=local,
                           encodings_tied=raw,sum_over_specifications=checksum))
    return dict(by_route=result, chosen=max(range(8),key=lambda j: result[j]['net']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',type=Path)
    args = parser.parse_args()
    result = verify(args.first.read_text() if args.first else repeat())
    path = HERE/'selected.json'
    if args.first:
        with path.open('x') as out:
            out.write(json.dumps(result,indent=2)+'\n')
    require(result==json.loads(path.read_text()),'selection drift')
    print('chosen',result['chosen'])


if __name__ == '__main__':
    main()
