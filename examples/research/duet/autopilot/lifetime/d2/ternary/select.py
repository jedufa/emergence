"""A full search of the finite one-bit ledger with an intervening third cue."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from ..bit.ledger import below, draws, require

HERE = Path(__file__).resolve().parent
CLASSES = ('unrestricted', 'full', 'additive', 'one_step', 'no_gain', 'no_cue')
ALLOWED = ((0, 1, 3, 7), (0, 4, 6, 7))


def cases(training=True, gap=0):
    """Both polarities share every cue. Low bit gives intake sign for a gather."""
    for idx in range(16 if training else 128):
        stream = draws('ternary-fit' if training else 'ternary-test', idx)
        series = [[], []]
        for phase in range(3):
            n, pause, width = 24, 12, gap
            if training:
                n = 16 + below(stream, 16)
                pause = 4 + below(stream, n-7)
                width = 1 + below(stream, 8)
            for i in range(n):
                cue = 2*below(stream, 2)
                for sign, row in enumerate(series):
                    if i == pause:
                        row.extend([2]*width)
                    row.append(2*cue + int(cue//2 == (sign ^ (phase & 1))))
        yield from series


def tables():
    raw = ''.join(''.join(map(str,row))+'\n' for row in cases())
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d)/'rate'
        subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',
                        HERE/'score.cpp','-o',exe],check=True)
        output = subprocess.check_output([exe], input=raw.encode('ascii'))
    scores = list(map(int, output.splitlines()))
    require(len(scores) == 1 << 18, 'ledger length')
    return scores, sha256(output).hexdigest()


def monotone(a):
    return (a & 7) not in (2, 5) and (a >> 3) not in (2, 5)


def legal(a,t):
    low, high = a & 7, a >> 3
    full = monotone(a)
    additive = any(low in x and high in x for x in ALLOWED)
    return (True, full, additive, full and (t & 63) == t >> 6,
            full and (t & 0x555) == ((t >> 1) & 0x555),
            full and (t & 63) % 21 == 0 and (t >> 6) % 21 == 0)


def play(a,t,row,reset=False):
    state = net = hits = after = changes = pauses = 0
    prev = None
    for value in row:
        if reset and prev == 2 and value != 2:
            state = 0
        i = 3*state + value//2
        gather = (a >> i) & 1
        delta = -1 + gather * (5 if value % 2 else -7)
        next_state = (t >> (2*i+(delta > 0))) & 1
        if value == 2:
            changes += state != next_state
            pauses += 1
        else:
            hit = gather == value % 2
            hits += hit
            after += (prev == 2 and hit)
        net += delta
        state = next_state
        prev = value
    return dict(net=net, correct=hits, post=after, switches_in_pause=changes, blanks=pauses)


def select(scores):
    ranked = {name: [] for name in CLASSES}
    counts = dict.fromkeys(CLASSES,0)
    for code, score in enumerate(scores):
        a, t = divmod(code,4096)
        for k, keep in zip(CLASSES, legal(a,t), strict=True):
            if keep:
                counts[k] += 1
                top = ranked[k]
                if not top or score > scores[top[0]]:
                    top.clear()
                if not top or score == scores[top[0]]:
                    top.append(code)
    winners = {}
    for key, group in ranked.items():
        a,t = divmod(group[0],4096)
        net = scores[group[0]]
        require(net == sum(play(a,t,row)['net'] for row in cases()), 'independent ledger drift')
        winners[key] = dict(A=a,T=t,net=net,ties=len(group),codes=counts[key])
    freeze = {k:{i:winners[k][i] for i in ('A','T')} for k in ('full','additive','one_step')}
    return freeze, winners, ranked['full']


if __name__ == '__main__':
    scores, digest = tables()
    freeze, winners, top = select(scores)
    path = HERE/'selected.json'
    if not path.exists():
        with path.open('x') as out:
            out.write(json.dumps(freeze,indent=2)+'\n')
    require(json.loads(path.read_text()) == freeze, 'selection drift')
    print(digest, sum(map(len, cases())), 'ticks')
    for key, entry in winners.items():
        print(key, entry)
