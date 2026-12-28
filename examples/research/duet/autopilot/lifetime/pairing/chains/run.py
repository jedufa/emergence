"""Compare four controller transmission policies on fixed donation records."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from ..run import check, choices, decode, digest, pair_key, panel, transmission
from ...transmission.native import d5, opening

HERE = Path(__file__).resolve().parent
PINS = {
    'PLAN.md': 'f2cb200bebf789d560d11ff24762076771acf6d08ca49e17f0ba824a398a00bf',
    '../pilot/results.json': 'b4f49419342161161c556098defbdea0ab0e0150c059d02a30120e93391f5160',
    '../../transmission/data/results.json': 'a1e0eae637db05c84303d6e08c8528e65dce485091c9e5511dabd80ab8cface0',
}
ARMS = ('ordinary', 'sham', 'a_first', 'b_first')


def synthetic():
    def strand(weight):
        return f's4333333{weight+3}33'

    return dict(first_child=5, seed=0, last=[10, 11, 12],
                entry=[[1, strand(1), strand(2)], [2, strand(3), strand(-1)],
                       [3, strand(-2), strand(-3)], [4, 's', 's']],
                donors=[[2, 5], [2, 5], [4, 7], [13, 14], [17, 8], [12, 14], [20, 17], [22, 18]])


BOUNDARIES = (57600, 57601, 57602, 57603, 64800, 64800, 64801, 64802)


def propagate(data, clock):
    """Use each arm's actual earlier outputs as the next birth's parents."""
    entries, births = data['entry'], data['donors']
    source = [f"{len(entries)} {len(births)} {data['first_child']}"]
    labels, original = {}, {}
    for uid, a, b in entries:
        source.append(f'{uid} {a} {b}')
        check(uid not in original and uid < data['first_child'], 'entry')
        original[uid] = (a, b)
        labels.setdefault(a, 2*uid)
        labels.setdefault(b, 2*uid+1)
    histories = [original.copy() for _ in ARMS]
    output = bytearray()
    stats = [dict(seed=data['seed'], arm=arm, births=len(births), active=0, installed=0, changed=0,
                  later=0, later_pair=0, later_response=0, final=len(data['last']),
                  final_pair=0, final_response=0) for arm in ARMS]
    for i, ((x, y), tick) in enumerate(zip(births, clock, strict=True)):
        uid = data['first_child']+i
        source.append(f'{x} {y} {tick}')
        for j, (row, pool) in enumerate(zip(stats, histories, strict=True)):
            check(x//2 in pool and y//2 in pool and x//2 != y//2 and uid not in pool, 'ancestry')
            a, b = pool[x//2], pool[y//2]
            proposed = (a[x%2], b[y%2])
            active = 57601 <= tick <= 64800
            equal = len(decode(a)) == len(decode(b)) == len(decode(proposed))
            install = bool(j and active and equal)
            chosen = (a, b)[(i+int(j == 3)) % 2]
            final = pool[uid] = chosen if install and j >= 2 else proposed
            check(len(decode(proposed)) == len(decode(final)), 'price width')
            ordinary = histories[0][uid]
            check(j != 1 or final == ordinary, 'sham changed sequence')
            changed = final != proposed
            altered = panel(final) != panel(ordinary)
            row['active'] += active
            row['installed'] += install
            row['changed'] += changed
            if tick > 64800:
                check(not changed and not install, 'override after switch')
                row['later'] += 1
                row['later_pair'] += pair_key(final) != pair_key(ordinary)
                row['later_response'] += altered
            fields = (install, changed, labels[final[0]], labels[final[1]], altered)
            output.extend((' '.join(str(int(v)) for v in fields)+'\n').encode('ascii'))
    for row, pool in zip(stats, histories, strict=True):
        for uid in data['last']:
            row['final_pair'] += pair_key(pool[uid]) != pair_key(histories[0][uid])
            row['final_response'] += panel(pool[uid]) != panel(histories[0][uid])
    return ('\n'.join(source)+'\n').encode('ascii'), bytes(output), stats


def archive():
    for path, pin in PINS.items():
        check(digest((HERE/path).read_bytes()) == pin, 'input drift '+path)
    history = transmission.verify()
    raw, expected, fixture = propagate(synthetic(), BOUNDARIES)
    check(all(r['changed'] and r['later_response'] for r in fixture[2:]), 'ineffective control')
    raw, expected = bytearray(raw), bytearray(expected)
    rows = []
    for r in csv.DictReader((transmission.DATA/'worlds.csv').read_text().splitlines()):
        if r['cohort'] != 'births':
            continue
        path = transmission.DATA/(r['seed']+'.json')
        source = path.read_bytes()
        check(digest(source) == history['hashes'][path.name], 'unexpected source')
        data = json.loads(source)
        n = len(data['donors'])
        clock = [57601]*(n//2)+[64801]*(n-n//2)
        block, result, stats = propagate(data, clock)
        raw.extend(block)
        expected.extend(result)
        rows.extend(stats)
    check(len(rows) == len(ARMS)*history['worlds'] and
          sum(r['births'] for r in rows) == len(ARMS)*history['births'], 'coverage')
    return bytes(raw), bytes(expected), rows


def customize(cu, header, directory, alternate):
    d5.stress.customize(cu, header, directory, alternate)
    source = directory.parent.parent/'autopilot/lifetime/pairing/pilot/check.cpp'
    source.write_text(opening.replace(source, source.read_text(), 'int main()', 'int operation_fixture()'))


def native_check(raw, expected):
    sources = {}
    for mode in d5.MODES:
        with tempfile.TemporaryDirectory() as tmp:
            executable = opening.build(Path(tmp), mode, HERE/'check.cpp', customize=customize)
            root = Path(tmp)/(mode+'-source')
            names = subprocess.check_output(
                ['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', (HERE/'check.cpp').relative_to(d5.REPO)],
                cwd=root, text=True).replace('\\\n', ' ').split()[1:]
            paths = {(root/name).resolve().relative_to(root) for name in names}
            sources[mode] = digest(''.join(f'{digest((root/p).read_bytes())}  {p}\n'
                                           for p in sorted(paths)).encode('ascii'))
            actual = subprocess.check_output([executable], input=raw, timeout=180)
            check(actual == expected, 'native chain disagreement')
    check(len(set(sources.values())) == 2, 'identical builds')
    return sources


def verify(native=False, record=False):
    check(not record or native, 'record needs native operation checks')
    raw, expected, rows = archive()
    if native:
        sources = native_check(raw, expected)
    else:
        sources = json.loads((HERE/'results.json').read_bytes())['sources']
        check(set(sources) == set(d5.MODES) and len(set(sources.values())) == 2 and
              all(len(v) == 64 for v in sources.values()), 'native source metadata')
    table = choices.table(rows)
    report = dict(protocol='duet.pairing.chain.v1', inputs=PINS, sources=sources,
                  operation=digest((HERE/'../pilot/operation.hpp').read_bytes()),
                  fixture=digest((HERE/'check.cpp').read_bytes()),
                  inherited_fixture=digest((HERE/'../pilot/check.cpp').read_bytes()),
                  stream=digest(raw), expected=digest(expected), worlds=digest(table))
    for name, body in [('worlds.csv', table),
                       ('results.json', (json.dumps(report, indent=2, sort_keys=True)+'\n').encode())]:
        if record:
            transmission.a.save(HERE/name, body)
        check((HERE/name).read_bytes() == body, 'output drift '+name)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--native', action='store_true', help='also compile and replay both native checks')
    cli.add_argument('--record', action='store_true', help='save derived tables if absent')
    args = cli.parse_args()
    worlds = verify(args.native, args.record)
    print(len(worlds), 'world-arm records')
