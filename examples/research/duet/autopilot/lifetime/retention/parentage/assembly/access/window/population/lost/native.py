"""Replay only the 15 archived losses using the two pinned membership observers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

from examples.research.duet.autopilot.lifetime.transmission import run as source
from ... import native as window

n, check, digest = window.n, window.check, window.digest
START = window.START
HERE = Path(__file__).resolve().parent
PLAN = window.HERE/'population/lost/PLAN.md'
PRIVATE = ('exits', 'births')


def panel():
    saved = source.verify()
    prior = json.loads(n.d5.RESULT.read_bytes())
    check(digest(n.d5.PANEL.read_bytes()) == prior['panel_sha256'] == saved['panel_sha256'],
          'historical panel')
    ref = {r['seed']: r for r in prior['rows']}
    rows = n.d5.assignments()
    selected = [r for r in rows if int(r['active']) and not int(r['normal_active'])]
    check(len(rows) == 17 and len(selected) == 15 and
          sum(not int(r['active']) for r in rows) == 1 and
          sum(bool(int(r['normal_active'])) for r in rows) == 1, 'historical strata')
    cases = []
    for row in selected:
        seed = int(row['seed'])
        archive = json.loads((source.DATA/f'{seed}.json').read_bytes())
        check(int(row['ticks']) == START and int(row['normal_ticks']) > 0 and
              len(archive['entry']) == int(row['active']) and archive['last'], 'exposure')
        cases.append((row, ref[seed], archive))
    sources = json.loads((window.HERE/'results.json').read_bytes())['native']['sources']
    check(set(sources) == set(n.d5.MODES) and len(set(sources.values())) == 2, 'observer builds')
    return cases, sources


def build(root, mode, expected):
    def patch(cu, header, directory, alternate):
        n.customize(cu, header, directory, alternate)
        # Reuse the exact window observer. Check the historical source identity
        # including the transformation before replaying any population.
        path = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
        code = path.read_text()
        for before, after in (
            ('    Levels member', (window.HERE/'observe.hpp').read_text() + '\n    Levels member'),
            ('        flow.open(base+".flow");',
             '        flow.open(base+".flow"); exits.open(base+".exits"); assert(exits);'),
            ('        Loop::after(z,tick);', '        Loop::after(z,tick); observe_window(z,tick);'),
            ('    w.flow.close();', '    w.exits.close(); assert(w.exits);\n    w.flow.close();')
        ):
            code = n.opening.replace(path, code, before, after)
        path.write_text(code)
    exe = n.opening.build(root, mode, n.a.HERE/'depth.cpp', customize=patch)
    check(n.a.source(exe) == expected, 'membership observer drift')
    return exe


def capture(exe, case):
    row, ref, archive = case
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        base = Path(tmp)/'archive'
        flow, _ = n.capture(exe, base, row, ref)
        reconstructed = source.analysis.compress(flow, 257+int(row['births']), len(archive['last']))
        reconstructed.update(native_sha256=digest(flow), seed=int(row['seed']))
        check(reconstructed == archive, 'donations or endpoint drift')
        events = n.PARENTS.iter_unpack(base.with_suffix('.parents').read_bytes())
        births = b''.join(n.PARENTS.pack(*event) for event in events if event[0] > START)
        exits = base.with_suffix('.exits').read_bytes()
        check(len(exits.splitlines()) == 1+int(row['normal_ticks']) and
              len(births) == len(archive['donors'])*n.PARENTS.size, 'boundary coverage')
        return exits, births


def receipt(sources, records):
    return dict(sources=sources, plan_sha256=digest(PLAN.read_bytes()),
                archive_sha256=digest((source.DATA/'results.json').read_bytes()),
                records=records)


def write(path, raw):
    with path.open('xb') as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)


def observe(folder, workers):
    folder = window.private_work(folder, empty=True)
    cases, sources = panel()
    hashes = {}
    check(1 <= workers <= 4, 'use one to four parallel replays')
    for mode in n.d5.MODES:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            exe = build(Path(tmp), mode, sources[mode])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = pool.map(lambda case: capture(exe, case), cases)
                for index, records in enumerate(jobs, 1):
                    for suffix, raw in zip(PRIVATE, records, strict=True):
                        name = f'{index:02d}.{suffix}'
                        if mode == n.d5.MODES[0]:
                            write(folder/name, raw)
                            hashes[name] = digest(raw)
                        else:
                            check((folder/name).read_bytes() == raw, 'observer disagreement')
                    print(mode, index, 'of', len(cases), 'verified', flush=True)
    write(folder/'native.json', source.encode(receipt(sources, hashes)))


def read(folder):
    folder = window.private_work(folder)
    cases, sources = panel()
    hashes, records = {}, []
    for index in range(1, len(cases)+1):
        row = []
        for suffix in PRIVATE:
            name = f'{index:02d}.{suffix}'
            path = folder/name
            check(not path.is_symlink() and path.is_file(), 'missing private record')
            raw = path.read_bytes()
            hashes[name] = digest(raw)
            row.append(raw)
        records.append(tuple(row))
    path = folder/'native.json'
    check(not path.is_symlink() and path.read_bytes() == source.encode(receipt(sources, hashes)),
          'private observation drift')
    return cases, records, digest(path.read_bytes())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='fresh private external directory')
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    observe(args.work, args.workers)
    print('All historical losses agreed in both builds.')
