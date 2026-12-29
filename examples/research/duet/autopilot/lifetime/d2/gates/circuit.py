"""Exact mappings from a signed two-stage circuit to the ternary ledger."""
from itertools import product
from pathlib import Path
import subprocess
import tempfile

from ..ternary import select as s

HERE = Path(__file__).resolve().parent
ALL = 3**11
ORIGIN = ALL//2
OFF = dict(full=(), no_action_product=(3,), no_update_products=(8,9,10),
           additive=(3,8,9,10), no_update_cue=(6,8,10), no_update_gain=(7,9,10),
           no_hx=(8,), no_hg=(9,), no_xg=(10,))
CELLS = tuple(product((-1,1),(-1,0,1)))


def encode(weights):
    result = 0
    for w in weights:
        result = 3*result+w+1
    return result


def decode(code):
    return tuple((code//3**i) % 3-1 for i in reversed(range(11)))


def compile_table(w):
    b,a,c,d,e,f,j,l,r,m,n = w
    act = trans = 0
    motor, update = 99,99
    for i,(h,x) in enumerate(CELLS):
        y = b+a*h+c*x+d*h*x
        take = y > 0
        act |= int(take) << i
        motor = min(motor,abs(y))
        for bit,g in enumerate((-1,1)):
            u = e+f*h+j*x+l*g+r*h*x+m*h*g+n*x*g
            trans |= int(u > 0 or u == 0 and h == 1) << (2*i+bit)
            if not bit or take and x:
                update = min(update,abs(u))
    return act*4096 + trans, motor, update


def landscape():
    scores,digest = s.tables()
    by_code, margins, costs = [], [], []
    for w in product((-1,0,1),repeat=11):
        table,motor,update = compile_table(w)
        by_code.append(table)
        margins.append((motor,update))
        costs.append(sum(map(abs,w)))
    net = [scores[table] for table in by_code]
    return net, costs, by_code, margins, digest


def propagate(net,costs,turns):
    payload = f'{turns}\n' + ''.join(f'{a} {b}\n' for a,b in zip(net,costs,strict=True))
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/'flow'
        subprocess.run(['g++','-O3','-std=c++17','-Wall','-Wextra','-Werror',
                        HERE/'flow.cpp','-o',exe],check=True)
        return subprocess.check_output([exe],input=payload,text=True)


if __name__ == '__main__':
    net,costs,_,_,_ = landscape()
    print(propagate(net,costs,sum(map(len,s.cases()))),end='')
