"""Generate and independently audit the fixed six-row living control."""
from hashlib import sha256
from pathlib import Path
import subprocess

from ..ecology import run as e
from ..living import native as living
from ..reversal import census

HERE = Path(__file__).resolve().parent
MODES = ('five', 'gather', 'rest', 'one', 'two', 'irrelevant', 'unchanged', 'reset', 'sham')
PHASES = (4, 5, 6)
POLARITIES = (1, -1)
STOCKS = ('32', 'abundant')
WIDTH = 6
check = e.check


def schedule(index):
    def order(label, values):
        def draw(i):
            return sha256(f'duet.threshold.v1/{index}/{label}/{i}'.encode()).digest()
        return sorted(values, key=lambda x: (draw(x), x))

    first, second = order('duration', PHASES)[:2]
    offers = []
    for packet in range(first+second+4):
        # The identities 0..3 label the middle offers by appearance order.
        good = set(order(f'quality/{packet}', range(4))[:2])
        count = 0
        for j in order(f'cue/{packet}', range(6)):
            cue = (-1, 0, 0, 0, 0, 1)[j]
            offers.append((cue, 1 if count in good else -1))
            count += int(cue == 0)
    return 6*first, 6*second, offers


def quality(cue, noise, middle, mode):
    return int(cue > 0 or (cue == 0 and (noise if mode == 'irrelevant' else middle) > 0))


def customize(cu, header, directory, alternate):
    living.customize(cu, header, directory, alternate)
    root = directory.parent.parent/'autopilot/lifetime'
    # Drop both disposable development CLIs. Keep the actual W32 decision,
    # exposure, isolation and direct-cost observer intact.
    for path, anchor in (('longitudinal/late.cpp', 'void living_probe(Arena&,const RosterSample&);'),
                         ('ecology/probe.cpp', 'void one_stock(Arena& z,const RosterSample& parent) {')):
        src = root/path
        text = src.read_text()
        check(text.count(anchor) == 1, 'fixture source drift')
        src.write_text(text.split(anchor)[0])


def build(work, mode):
    source = HERE/'fixture.cpp'
    exe = e.opening.build(work, mode, source, customize=customize)
    files = census.stamp(exe, mode, source, (
        '../threshold/fixture.py', '../threshold/LIVE_PLAN.md', '../ecology/run.py',
        '../living/native.py', 'census.py'))
    return exe, files


def observe(exe, stock, index):
    first, second, offers = schedule(index)
    inputs = f'{0 if stock == "abundant" else stock} {first} {second}\n'
    inputs += ''.join(f'{cue} {noise}\n' for cue, noise in offers)
    raw = subprocess.check_output([exe, exe.parent/'observer'], input=inputs.encode(), timeout=120)
    return raw


def genome(mode):
    # Rebuild coefficients separately from the native routine.
    policy = [0]*112
    policy[::16] = [0, -1, -1, -1, -1, -1 if mode == 'rest' else 1, -1]
    policy[88] = 10
    genes = [0]*90
    genes[0] = 1
    for i, k in enumerate((10, 22, 36, 52)):
        genes[k+9+2*i] = 1
    lag = {'one': 1, 'two': 2}.get(mode, 5)
    genes[70] = 1
    genes[79+2*(lag-1)] = -1
    genes[77] = int(mode not in ('gather', 'rest'))
    return policy, genes


def branch(data, person, stock, plan, initial, mode):
    first, second, offers = plan
    policy, genes = genome(mode)
    p = dict(person, policy=policy)
    energy, health, hidden = 128, 96, [0]*WIDTH
    alive = True
    steps = []
    for t, row in enumerate(data):
        check(alive and t < len(offers), 'invalid revival or extra step')
        if mode == 'reset' and t in (first, first+second):
            hidden = [0]*WIDTH
        cue, noise = offers[t]
        sign = -initial if mode != 'unchanged' and first <= t < first+second else initial
        d = e.unpack(row, WIDTH)
        check((d['tick'], d['age'], d['uid'], d['site'], d['cue'], d['good']) ==
              (t, t, 1, p['site'], cue, quality(cue, noise, sign, mode)), 'identity or offer')
        check((d['before'], d['health'], d['hidden']) == (energy, health, hidden), 'state mismatch')
        check(d['stock'] == 32 if stock == '32' else d['stock'] > 64, 'stock mismatch')
        e.validate_step(d, p, genes, 96)
        check(d['action'] in (0, 5) and (not cue or d['action'] == (5 if cue > 0 else 0)),
              'unexpected winner')
        steps.append(d)
        energy, health, hidden, alive = d['after'], d['remaining'], d['updated'], d['alive']
    check(not alive or len(steps) == len(offers), 'missing decisions')
    return steps


def audit(raw, stock, index):
    first, *rows = raw.decode('ascii').splitlines()
    label, *values = first.split()
    check(label == 'body' and stock in STOCKS, 'fixture header')
    person = dict(zip(('site', 'uptake', 'lifespan', 'movement'), map(int, values), strict=True))
    check(0 <= person['site'] < 1024 and 4 <= person['uptake'] <= 7
          and 384 <= person['lifespan'] <= 511 and person['movement'] in (1, 2), 'body')
    plan = schedule(index)
    groups = []
    for line in rows:
        tag, *nums = line.split()
        if tag == 'branch':
            groups.append((tuple(map(int, nums)), []))
        else:
            check(tag == 'step' and groups, 'unexpected record')
            groups[-1][1].append(list(map(int, nums)))
    expected = [(s, k) for s in POLARITIES for k in range(len(MODES))]
    check([key for key, _ in groups] == expected, 'missing or duplicated branch')
    traces = {(s, MODES[k]): branch(rows, person, stock, plan, s, MODES[k])
              for (s, k), rows in groups}
    for s in POLARITIES:
        check(traces[s, 'five'] == traces[s, 'sham'], 'sham mismatch')
        for name in ('irrelevant', 'unchanged'):
            e.common_prefix(traces[s, 'five'], traces[s, name])
    check(traces[1, 'irrelevant'] == traces[-1, 'irrelevant'], 'quality control leak')
    for mode in MODES:
        e.common_prefix(traces[1, mode], traces[-1, mode])
    return person, traces
