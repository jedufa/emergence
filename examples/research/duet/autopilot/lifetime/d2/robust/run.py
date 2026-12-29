"""Cross-check each final state and motor vote against both scalar readers."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile

from . import probe as p
from ...reversal import native as n

HERE = Path(__file__).resolve().parent
FILE = HERE/'results.json'


def grid(mode, a):
    for d, g, (s,h,q) in product(range(1,48), p.GAPS, p.AXES):
        yield p.ZERO, p.ordered(a,d,g,s,h,q), True, p.final(mode,a,d,g,s,h,q)


def controls(net):
    for d,g in product((36,35), p.GAPS):
        for case,j in p.probes(g):
            for s,h,q in p.AXES:
                yield p.control(net,d,g,s,h,q,case,j)


def trial(network, cases):
    left, right = network.strands()
    p.check(len(left) == 90 and not right, 'wrong strands')
    bases = ' '.join(map(str, left))
    requests, answers = [], []
    for initial, tape, diagonal, final in cases:
        fields = ' '.join(map(str, (*initial, *((0,)*7), *tape)))
        requests.append(f'6 0 96 {int(diagonal)} {len(tape)} {bases} {fields}\n')
        score = 96 * network.signed(final)
        winner = 5 if score > 0 else 0
        row = tape[-1], *final, -score, 0, 0, 0, 0, score, 0, winner
        answers.append((len(tape), ','.join(map(str,row)).encode()))
    return ''.join(requests).encode(), answers


def compare(raw, expected):
    lines = raw.splitlines()
    stop = 0
    for length, answer in expected:
        stop += length
        p.check(stop <= len(lines) and lines[stop-1] == answer, 'native final state or action drift')
    p.check(stop == len(lines), 'extra native output')
    return stop


def replay(exe):
    received, sent = sha256(), sha256()
    segments = updates = 0
    for mode in p.MODES:
        network = p.design(mode)
        # One cue amplitude at a time. Never keep a full native trace on disk.
        batches = [grid(mode,a) for a in range(1,48)]
        if mode == 'both':
            batches.append(controls(network))
        for cases in batches:
            payload, expected = trial(network, cases)
            got = subprocess.check_output([exe], input=payload)
            updates += compare(got, expected)
            segments += len(expected)
            received.update(got)
            sent.update(payload)
    p.check(segments == 4*47*47*16 + 576, 'trial coverage')
    return dict(segments=segments, updates=updates, queries_sha256=sent.hexdigest(),
                traces_sha256=received.hexdigest())


def verify():
    hashes = []
    for mode in n.BUILDS:
        with tempfile.TemporaryDirectory() as work:
            exe = n.p.stress.driver.old.opening.build(
                Path(work), mode, n.HERE/'actor.cpp', customize=n.p.stress.customize)
            receipt = replay(exe)
            hashes.append(receipt)
            print(mode, 'verified', receipt['segments'], 'segments', flush=True)
    p.check(len(hashes) == 2 and hashes[0] == hashes[1], 'full trace discrepancy')
    return hashes[0]


def report():
    return dict(grid=p.measure(), controls=p.controls(), plan_sha256=n.digest((HERE/'PLAN.md').read_bytes()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--native', action='store_true', help='also replay both compiled readers')
    cli.add_argument('--record', type=Path, help='generate fresh aggregate with both compiled readers')
    args = cli.parse_args()
    evidence = report()
    if args.native or args.record:
        evidence['native'] = verify()
    if args.record:
        with args.record.open('xb') as f:
            f.write((json.dumps(evidence, indent=2, sort_keys=True)+'\n').encode())
    else:
        stored = json.loads(FILE.read_bytes())
        if not args.native:
            stored.pop('native')
        p.check(evidence == stored, 'robustness results differ')
    print('Passed both gaps at', evidence['grid']['both']['passed'], 'amplitudes')
