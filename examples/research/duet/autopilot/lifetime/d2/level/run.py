"""Reproduce the first bank search hit and check its state mechanism."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from ..represent.circuit import Circuit
from ..represent import run as r

HERE = Path(__file__).resolve().parent
ZERO = (0,) * 6
NET = Circuit(((1,1), (0,1,0), (0,1,0,1), (1,-1,-1,1,-1),
               (1,0,0,-1,1,-1), (1,1,-1,0,1,0,0)), (-3,-2,3,-3,2,-2))
COST = (127040,21815437,2,12097)


def search():
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'find'
        subprocess.run(['g++','-std=c++20','-O3',HERE/'search.cpp','-o',path], check=True)
        lines = subprocess.check_output([path],text=True).splitlines()
    vote, *rows, costs = [tuple(map(int, x.split())) for x in lines]
    r.check(Circuit(tuple(rows), vote) == NET and costs == COST, 'search result changed')


def clip(x):
    return min(1023, max(-1023, x))


def query(prefix, x):
    """Two equal query readings from any of the eight actual pre-query states."""
    a,b,c,d,e,_ = prefix
    r.check(b == a-48 and c == 1023, 'query boundary')
    offset = 1023-a-b
    d1 = x+offset-d
    e1 = clip(x-1023+d-e)
    return a+2*x, a+x, 1023, d-48-x, clip(x-1023+d1-e1), 3*x+offset-d


def mechanism(audit):
    entries = {}
    for first,low in r.task.HISTORIES:
        tape,_ = r.question('level', 7, first, low, 0)
        trace = [ZERO]
        for x in tape:
            trace.append(NET.step(trace[-1], x))
        r.check(trace[9][:3] == (432,384,1023), 'different common state')
        entries[first,low] = dict(c_hit=next(i for i,row in enumerate(trace) if row[2] == 1023),
                                  d9=trace[9][3], e9=trace[9][4],
                                  endpoints=[list(trace[t][3:5]) for t in (13,14)])
    results = {}
    for g in r.task.GAPS:
        normal = audit.answers(NET,'level',g)
        r.check(r.hits(normal) == 8 and audit.answers(NET,'level',g,'sham') == normal, 'sham')
        # Recombine only detached states after the ninth reading. The last
        # row has no outgoing links and cannot affect any later response.
        states = {}
        for first,low in r.task.HISTORIES:
            prefix,_ = r.question('level',g,first,low,0)
            states[first,low] = audit.advance(NET,ZERO,prefix[:9])
        swaps = {}
        for names in ('none','D','E','DE','full'):
            votes = []
            for first,low,key in r.task.QUESTIONS:
                prefix,cue = r.question('level',g,first,low,key)
                factual, other = states[first,low], states[first,1-low]
                altered = tuple(y if names == 'full' or letter in names else x
                                for letter,x,y in zip('ABCDEF',factual,other,strict=True))
                before = audit.advance(NET,altered,prefix[9:])
                last = audit.advance(NET,before,cue)
                r.check(query(before,cue[0]) == last, 'two-step reduction')
                votes.append(NET.signed(last))
            swaps[names] = votes
        r.check(swaps['none'] == normal and swaps['DE'] == swaps['full'] and
                r.hits(swaps['full']) == 0, 'swapped history')
        results[str(g)] = dict(votes=swaps,
                               reset=r.hits(audit.answers(NET,'level',g,'reset')),
                               diagonal_off=r.hits(audit.answers(NET,'level',g,'ablated')),
                               ordered=r.hits(audit.answers(NET,'order',g)))
    return dict(pre_query=list(entries.values()), gaps=results)


def transfer(audit):
    def amplitude(a, d, g):
        votes = []
        for first,low,key in r.task.QUESTIONS:
            c = 48+a if first else 48-a
            query_value = 48+a if key else 48-a
            val = 48-d if low else 48+d
            tape = (c,c,val,48,96-c,96-c,96-val,*((48,)*g),query_value,query_value)
            votes.append(NET.signed(audit.advance(NET,ZERO,tape)))
        return r.hits(votes)
    changes = [(23,36),(25,36),(18,36),(24,35),(24,37),(24,30)]
    return dict(gaps_0_to_40=[r.hits(audit.answers(NET,'level',g)) for g in range(41)],
                amplitudes={f'{a}_{d}':[amplitude(a,d,g) for g in r.task.GAPS] for a,d in changes})


def report(native=False):
    audit = r.Audit()
    record = mechanism(audit)
    record['transfer'] = transfer(audit)
    inputs, expected = audit.streams()
    if native:
        r.native.verify(inputs,expected)
    left,right = NET.strands()
    record.update(search_cost=list(COST), left=list(left), right=list(right), unit_edits=sum(map(abs,left)),
                  plan_sha256=r.digest((HERE/'PLAN.md').read_bytes()), segments=len(audit.payload),
                  updates=len(audit.truth), inputs_sha256=r.digest(inputs), outputs_sha256=r.digest(expected))
    return record


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--search', action='store_true', help='also compile and repeat the bank search')
    cli.add_argument('--native', action='store_true', help='also verify both native builds')
    cli.add_argument('--record', type=Path, help='record a verified result at a new path')
    args = cli.parse_args()
    if args.search or args.record:
        search()
    result = report(args.native or args.record)
    raw = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(raw)
    else:
        r.check(raw == (HERE/'results.json').read_bytes(), 'level example changed')
    print(result['updates'], 'verified updates')
