"""Audit the prospective paired-width operation on isolated historical births."""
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
    '../PROSPECTIVE.md': 'db3e8e0ebabe116e5c3b0dfdf929175b7f61b3864e6d340c6bc07a9383b59da0',
    '../../transmission/data/results.json': 'a1e0eae637db05c84303d6e08c8528e65dce485091c9e5511dabd80ab8cface0',
}


def code(child, left, right):
    """Bit zero for eligibility, then changes relative to the ordinary child."""
    if len({len(decode(pair)) for pair in (left, right, child)}) > 1:
        return 0
    return (1 + 2*(pair_key(child) != pair_key(left)) + 4*(pair_key(child) != pair_key(right))
            + 8*(panel(child) != panel(left)) + 16*(panel(child) != panel(right)))


def material(data):
    entries = data['entry']
    raw = [f"{len(entries)} {len(data['donors'])} {data['first_child']}"]
    raw.extend(f'{uid} {a} {b}' for uid, a, b in entries)
    living = {uid: (a, b) for uid, a, b in entries}
    observed = []
    for uid, (x, y) in enumerate(data['donors'], data['first_child']):
        raw.append(f'{x} {y}')
        check(x//2 in living and y//2 in living and x//2 != y//2 and uid not in living,
              'invalid donation')
        left, right = living[x//2], living[y//2]
        child = (left[x % 2], right[y % 2])
        observed.append(code(child, left, right))
        living[uid] = child
    return ('\n'.join(raw)+'\n').encode('ascii'), bytes(observed)


def counts(records):
    eligible = [r for r in records if r]
    check(all(r < 32 and r & 1 and (r >> 3) & ~(r >> 1) == 0 for r in eligible),
          'impossible operation record')
    result = dict(births=len(records), eligible=len(eligible))
    for label, offset in (('pair', 1), ('response', 3)):
        alternatives = [((r >> offset) & 3).bit_count() for r in eligible]
        for n in range(3):
            result[label+'_'+str(n)] = alternatives.count(n)
    return result


def archive():
    for path, pin in PINS.items():
        check(digest((HERE/path).read_bytes()) == pin, 'input drift '+path)
    history = transmission.verify()
    rows = []
    raw, records = bytearray(), bytearray()
    for r in csv.DictReader((transmission.DATA/'worlds.csv').read_text().splitlines()):
        if r['cohort'] != 'births':
            continue
        file = transmission.DATA/(r['seed']+'.json')
        source = file.read_bytes()
        check(digest(source) == history['hashes'][file.name], 'unexpected source')
        block, result = material(json.loads(source))
        raw.extend(block)
        records.extend(result)
        rows.append(dict(seed=int(r['seed']), survived=int(r['survived']), **counts(result)))
    check(len(rows) == history['worlds'] and len(records) == history['births'], 'coverage')
    return bytes(raw), bytes(records), rows


def native_check(raw, expected):
    sources = {}
    for mode in d5.MODES:
        with tempfile.TemporaryDirectory() as tmp:
            executable = opening.build(Path(tmp), mode, HERE/'check.cpp', customize=d5.stress.customize)
            root = Path(tmp)/(mode+'-source')
            names = subprocess.check_output(
                ['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', (HERE/'check.cpp').relative_to(d5.REPO)],
                cwd=root, text=True).replace('\\\n', ' ').split()[1:]
            paths = {(root/name).resolve().relative_to(root) for name in names}
            sources[mode] = digest(''.join(f'{digest((root/p).read_bytes())}  {p}\n'
                                           for p in sorted(paths)).encode('ascii'))
            actual = subprocess.check_output([executable], input=raw, timeout=180)
            check(actual == b''.join(f'{n}\n'.encode('ascii') for n in expected), 'native mismatch')
    check(len(set(sources.values())) == 2, 'identical source builds')
    return sources


def verify(native=False, record=False):
    check(not record or native, 'record needs native operation checks')
    raw, results, rows = archive()
    if native:
        sources = native_check(raw, results)
    else:
        sources = json.loads((HERE/'results.json').read_bytes())['sources']
        check(set(sources) == set(d5.MODES) and len(set(sources.values())) == 2 and
              all(len(v) == 64 for v in sources.values()), 'native source metadata')
    table = choices.table(rows)
    report = dict(protocol='duet.pairing.operation.v1', inputs=PINS, sources=sources,
                  operation=digest((HERE/'operation.hpp').read_bytes()),
                  fixture=digest((HERE/'check.cpp').read_bytes()),
                  births=len(results), origins=len(rows), stream=digest(raw),
                  codes=digest(results), worlds=digest(table))
    for name, body in [('worlds.csv', table), ('results.json', (json.dumps(report, indent=2, sort_keys=True)+'\n').encode())]:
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
    print(len(worlds), 'histories,', sum(r['births'] for r in worlds), 'one-birth checks')
