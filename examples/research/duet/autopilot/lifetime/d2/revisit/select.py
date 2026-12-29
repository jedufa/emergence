"""Selection by energy over all small symbol-local machines."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from ..routing import select as r

HERE = Path(__file__).resolve().parent
require = r.require


def table(k,code):
    base = k+k*k
    require(1<=k<=5 and 0<=code<base**k,'machine code')
    rows = []
    for _ in range(k):
        code,d = divmod(code,base)
        if d<k:
            rows.append((0,d,d))
        else:
            loss,gain = divmod(d-k,k)
            rows.append((1,loss,gain))
    return rows


def reachable(machine):
    states = {0}
    for _ in machine:
        states |= {x for i in states for x in machine[i][1:]}
    return sorted(states)


def sample(machine):
    # For every reachable state which gathers, report how many refusals
    # follow a failed sample before the next attempt on this same symbol.
    waits = {}
    for i in reachable(machine):
        eat,h,_ = machine[i]
        if not eat:
            continue
        seen = set()
        while h not in seen and not machine[h][0]:
            seen.add(h)
            h = machine[h][1]
        waits[str(i)] = None if h in seen else len(seen)
    return waits


def training():
    rows = [[good for x,good,_,_ in series if x == symbol]
            for series in r.schedules('train') for symbol in range(4)]
    require(len(rows)==128 and all(len(row)==20 for row in rows),'training tape')
    return ''.join(' '.join(map(str,row))+'\n' for row in rows)


def replay(machine,row):
    states = [0]*4
    net = 0
    for x,good,_,_ in row:
        action,loss,gain = machine[states[x]]
        delta = -1+action*(5 if good else -7)
        states[x] = gain if delta>0 else loss
        net += delta
    return net


def repeat():
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/'local'
        subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',
                        HERE/'local.cpp','-o',exe],check=True)
        return subprocess.check_output([exe],text=True,input=training())


def verify(text):
    lines = text.splitlines()
    require(len(lines)==5,'state counts')
    rows = {}
    train = list(r.schedules('train'))
    for i,line in enumerate(lines,1):
        k,n,net,code,ties,total = map(int,line.split())
        require(i==k and n==(k+k*k)**k and 1<=ties<=n,'code counts')
        machine = table(k,code)
        require(sum(replay(machine,row) for row in train)==net,'scalar training')
        rows[str(k)] = dict(specifications=n,net=net,code=code,tied=ties,
                            reachable=reachable(machine),choices=machine,waits=sample(machine),
                            sum_over_specifications=total)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',type=Path)
    args = parser.parse_args()
    result = verify(args.first.read_text() if args.first else repeat())
    path = HERE/'selected.json'
    text = json.dumps(result,indent=2)+'\n'
    if args.first:
        with path.open('x') as out:
            out.write(text)
    require(path.read_text()==text,'selection drift')
    for k,item in result.items():
        print(k,item['net'],item['code'],item['tied'],item['choices'],item['waits'])


if __name__ == '__main__':
    main()
