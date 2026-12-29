"""Count reacquisition mistakes directly from cue positions, without controller replays."""
from collections import Counter
from itertools import product
import json

from ..bit import ledger as b
from ..ternary import select as t

check = b.require


def read(folder, name):
    return json.loads((folder/name).read_bytes())


def cell(rule, width, i, state, gain):
    j = width*state+i
    return (rule['A'] >> j) & 1, (rule['T'] >> (2*j+gain)) & 1


def identities(binary, full, one_step):
    for h,c,g in product(range(2),repeat=3):
        gather = h ^ c
        if g and not gather:
            continue  # Rest cannot increase energy.
        expected = gather, c ^ g
        check(cell(binary,2,c,h,g) == expected, 'binary rule')
        for rule in (full, one_step):
            check(cell(rule,3,2*c,h,g) == expected, 'informative rule')
    for h in range(2):
        check(cell(full,3,1,h,0) == (0,h) and cell(one_step,3,1,h,0) == (0,0), 'blank rule')


def phase(left, right):
    """Return missed good offers before the first positive cue in the second half."""
    check(len(left) == len(right) == 24, 'phase length')
    # 0/1 encode negative scent and 4/5 positive. Odd values pay on gather.
    check(all(x in (0,1,4,5) and y == (x ^ 1) for x,y in zip(left,right,strict=True)), 'pair')
    check(len({(x//4) ^ (x%2) for x in left}) == 1, 'changed mapping')
    cues = [x//4 for x in left]
    check(set(cues[:12]) == {0,1}, 'both signs required before pause')
    check(1 in cues[12:], 'reacquisition may extend beyond phase')
    return cues[12:].index(1)


def report():
    binary = read(b.HERE,'selected.json')['full']
    ternary = read(t.HERE,'selected.json')
    identities(binary, ternary['full'], ternary['one_step'])
    data = read(t.HERE,'results.json')
    rows = list(t.cases(training=False,gap=0))
    check(len(rows) == 256 and all(len(row) == 72 for row in rows), 'schedule coverage')
    costs = Counter()
    for left,right in zip(rows[::2],rows[1::2],strict=True):
        for start in range(0,72,24):
            costs[phase(left[start:start+24],right[start:start+24])] += 1
    bad = sum(costs.values())
    missed = sum(n*count for n,count in costs.items())
    by_position = [sum(count for n,count in costs.items() if i <= n) for i in range(12)]
    check(sum(by_position) == missed+bad, 'position count')
    net = 5*missed+7*bad
    check(set(data['transfer']) == {'0','1','4','12','32','64'}, 'delays')
    for delay, block in data['transfer'].items():
        for signs, delayed in zip(rows,t.cases(False,int(delay)),strict=True):
            expected = []
            for start in range(0,72,24):
                expected.extend(signs[start:start+12]+[2]*int(delay)+signs[start+12:start+24])
            check(delayed == expected, 'different offers')
        full = block['full']
        for other in (block['one_step'],block['reset']):
            difference = [full[k]-other[k] for k in ('post','correct','net')]
            check(difference == ([bad,missed+bad,net] if int(delay) else [0]*3), 'ledger mismatch')
    return dict(paired_phases=bad, missed_good=missed, extra_bad=bad,
                additional_correct=missed+bad, advantage=net, by_position=by_position)


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))
