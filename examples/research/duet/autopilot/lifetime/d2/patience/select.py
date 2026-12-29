"""A paid-sample ledger with one experimental history bit."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from ..bit.ledger import below, draws, require

HERE = Path(__file__).resolve().parent
T = 96
WAITS = (*range(9),12,16,T)
TRAIN = ('stationary','slow','fast')
TEST = (*TRAIN,'geometric','wake','settle','independent')
NAMES = ('full','one_step','no_bit')


def tapes(regime,fit):
    require(regime in (TRAIN if fit else TEST),'regime')
    for seed in range(16 if fit else 256):
        stream = draws(('clock-fit-' if fit else 'clock-test-')+regime,seed)
        series = []
        value = 0
        if regime in ('independent','geometric'):
            series.append(value)
            for _ in range(T-1):
                value ^= int(below(stream,2 if regime=='independent' else 10)==0)
                series.append(value)
        else:
            parts = {'wake':('stationary','slow'), 'settle':('slow','stationary')}.get(
                regime,(regime,))
            for kind in parts:
                n = T//len(parts)
                while n:
                    size = n if kind=='stationary' else 12+below(stream,8) if kind=='slow' else 3+below(stream,5)
                    series.extend([value]*min(n,size))
                    n -= min(n,size)
                    if n:
                        value ^= 1
        require(len(series)==T,'length')
        yield series
        yield [1-g for g in series]


def training():
    return [tape for regime in TRAIN for tape in tapes(regime,True)]


def payload():
    return ''.join(' '.join(map(str,row))+'\n' for row in training())


def decode(code):
    require(0<=code<12*24**4,'policy')
    q,j = divmod(code,12)
    cells = []
    for _ in range(4):
        q,x = divmod(q,24)
        cells.append([x//12,WAITS[x%12]])
    return dict(initial=WAITS[j],cells=cells)


def play(rule,row,treatment='intact'):
    bit,wait = 0,rule['initial']
    net = 0
    trace = []
    for t,good in enumerate(row):
        before = bit
        take = int(wait==0)
        delta = -1+take*(5 if good else -7)
        if take:
            bit,wait = rule['cells'][2*before+int(delta>0)]
            if treatment=='erase':
                bit = 0
            elif treatment=='sham':
                bit,wait = tuple([bit,wait])
        else:
            wait -= 1
        net += delta
        trace.append((t,take,delta,before,bit,wait))
    return net,trace


def verify(lines):
    out = {}
    for k,line in zip(NAMES,lines.splitlines(),strict=True):
        code,net,ties,size,total = map(int,line.split())
        rule = decode(code)
        require(0<ties<=size==dict(full=12*24**4,one_step=4*12**5,no_bit=12**3)[k],
                'domain size')
        require(net==sum(play(rule,row)[0] for row in training()),'ledger drift')
        if k != 'full':
            require(all(rule['cells'][x][0]==rule['cells'][x+2][0] for x in range(2)), 'state feedback')
        if k == 'no_bit':
            require(rule['cells'][:2]==rule['cells'][2:] and not any(
                h for h,_ in rule['cells']),'single bit active')
        out[k]=dict(code=code,net=net,ties=ties,size=size,checksum=total,**rule)
    return out


def repeat():
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/'clock'
        subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror',
                        HERE/'clock.cpp','-o',exe],check=True)
        return subprocess.check_output([exe],text=True,input=payload())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',type=Path)
    args = parser.parse_args()
    result = verify(args.first.read_text() if args.first else repeat())
    path = HERE/'selected.json'
    if args.first:
        with path.open('x') as out:
            out.write(json.dumps(result,indent=2)+'\n')
    require(result==json.loads(path.read_text()),'selection drift')
    for key,value in result.items():
        print(key,value)
