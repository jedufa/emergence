"""Reproduce the archived entries and verify all native observations in both builds."""
import argparse
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ..bit.ledger import draws, below
from ..patience import select
from ..physical import native as base

HERE = Path(__file__).resolve().parent
e, check = base.e, base.check
PIN = '30dad657e4b9a9bbe70130d1b7705ebd42a761511c5166fd79011a1b7ad2c85a'
PLAN = '015467523ca14869eb749c48022626db5ce67a6e21900e03f2fe2c9917182335'
ARMS = ('full', 'one_step', 'no_bit', 'reset', 'sham', 'retry3')
REGIMES = ('stationary', 'slow', 'fast')
TRIALS = [('stationary', 0)]+[(r, i) for r in REGIMES[1:] for i in range(8)]
HORIZON = 96


def selection():
    raw = (select.HERE/'selected.json').read_bytes()
    check(e.digest(raw) == PIN and e.digest((HERE/'PLAN.md').read_bytes()) == PLAN, 'selection or plan')
    tables = json.loads(raw)
    for name, code in zip(ARMS[:3], (2118648, 117720, 41544), strict=True):
        table = tables[name]
        check(table['code'] == code and select.decode(code) ==
              dict(initial=0, cells=table['cells']) and table['initial'] == 0, 'clock drift')
    return tables


def schedule(regime, index):
    check((regime, index) in TRIALS, 'unknown schedule')
    if regime == 'stationary':
        return [1]*HORIZON
    stream = draws('sampling-live-v1-'+regime, index)
    low, span = (12, 8) if regime == 'slow' else (3, 5)
    result, current = [], 1
    while len(result) < HORIZON:
        result.extend([current]*(low+below(stream, span)))
        current = -current
    return result[:HORIZON]


def message(archive):
    tables = selection()
    words = [archive['seed'], int(archive['capture']['agent'])]
    words.extend(tables[name]['code'] for name in ARMS[:3])
    for trial in TRIALS:
        words.extend(schedule(*trial))
    return (' '.join(map(str, words))+'\n').encode()


# Reuse this transport for other assays at the same four archived entries.
Panel = namedtuple('Panel', 'directory plan pin selection message')
DEFAULT = Panel(HERE, PLAN, PIN, selection, message)


def build(root, mode, stamps, panel=DEFAULT):
    def patch(cu, header, directory, alternate):
        base.ref.patch('8')(cu, header, directory, alternate)
        check(e.source_hash(root/mode) == stamps['8_'+mode], 'historical source drift')
        src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
        src.write_text(e.opening.replace(src, src.read_text(), '#include "../reference/relay.cpp"',
                                         (panel.directory/'readout.cpp').read_text()))
    return e.opening.build(root, mode, e.HERE/'probe.cpp', customize=patch)


def collect(exe, archive, panel=DEFAULT):
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        path = Path(tmp)/'frame'
        child = subprocess.run([exe, path], input=panel.message(archive),
                               capture_output=True, timeout=300)
        check(child.returncode == 0, 'native panel observer failed')
        hashes = [e.digest(path.with_suffix(k).read_bytes()) for k in ('.entry', '.entry.prior')]
        raw = (' '.join(hashes)+'\n').encode()+child.stdout
        base.verify(raw, archive)
        return raw


def receipt(archives, sources, transcript, panel=DEFAULT):
    check(len(archives) == 4 and set(sources) == {'main', 'alt'}
          and len(set(sources.values())) == 2, 'two builds and all entries required')
    return dict(plan_sha256=panel.plan, selection_sha256=panel.pin, reference_sha256=base.REFERENCE,
                readout_sha256=e.digest((panel.directory/'readout.cpp').read_bytes()), sources=sources,
                schedules_sha256=e.digest(b''.join(map(panel.message, archives))),
                transcript_sha256=transcript)


def observe(work, workers=2, panel=DEFAULT):
    work = base.private(work, True)
    check(1 <= workers <= 4, 'worker count')
    panel.selection()
    archives, stamps = base.anchors()
    sources, first = {}, []
    for mode in ('main', 'alt'):
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            exe = build(Path(tmp), mode, stamps, panel)
            sources[mode] = e.source_hash(exe)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, raw in enumerate(pool.map(lambda row: collect(exe, row, panel), archives)):
                    if mode == 'main':
                        first.append(raw)
                        base.write(work/f'{i}.gz', gzip.compress(raw, compresslevel=1, mtime=0))
                    else:
                        check(raw == first[i], 'native build disagreement')
                    print(mode, i+1, 'of', len(archives), 'verified', flush=True)
    meta = receipt(archives, sources, e.digest(b''.join(first)), panel)
    base.write(work/'receipt.json', e.emit(meta))


def read(work, panel=DEFAULT):
    work = base.private(work)
    archives, _ = base.anchors()
    def load(name):
        path = work/name
        check(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
              and not path.stat().st_mode & 0o077, 'missing private file')
        return path.read_bytes()
    records = [gzip.decompress(load(f'{i}.gz')) for i in range(len(archives))]
    raw = load('receipt.json')
    meta = receipt(archives, json.loads(raw)['sources'], e.digest(b''.join(records)), panel)
    check(raw == e.emit(meta), 'transcript drift')
    return meta, [(a, base.verify(v, a)) for a, v in zip(archives, records, strict=True)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='fresh private folder outside the checkout')
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    observe(args.work, args.workers)
