"""Reproduce the four historical entries and observe the six pause controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ..physical import native as base

HERE = Path(__file__).resolve().parent
e, check = base.e, base.check
SELECTED = base.ROOT/'ternary/selected.json'
PIN = 'a638914a1d04fe80f7d0f3557e98ed1064693972aef46530dd329fc0c40e1210'
PLAN = '15202b38ef2faf7cb7ea58cb6e56250e1d751b05a1aca242c3c5824432d2c6de'
KEY = 'duet.d2.interrupt.v1'
ARMS = ('full', 'additive', 'one_step', 'reset', 'sham', 'scrambled')
GAPS = (4, 12)


def selection():
    raw = SELECTED.read_bytes()
    check(e.digest(raw) == PIN and e.digest((HERE/'PLAN.md').read_bytes()) == PLAN, 'selection or plan')
    tables = json.loads(raw)
    check(tables == dict(full=dict(A=12, T=1424), additive=dict(A=4, T=1104),
                         one_step=dict(A=12, T=1170)), 'table drift')
    check(all((table['A'] >> shift) & 7 not in (2, 5)
              for table in tables.values() for shift in (0, 3)), 'nonmonotone action')
    return tables


def schedule(seed, gap):
    check(gap in GAPS, 'unregistered duration')
    rows = []
    for packet in range(12):
        prefix = f'{KEY}/{gap}/{seed}/{packet}/'
        keys = sorted(range(4), key=lambda k: (e.digest((prefix+str(k)).encode()), k))
        rows.extend(base.PAIRS[k] for k in keys)
    return rows


def message(archive):
    selected = selection()
    seed = archive['seed']
    words = [seed, int(archive['capture']['agent'])]
    words.extend(selected[k][label] for k in ARMS[:3] for label in ('A', 'T'))
    for gap in GAPS:
        words.append(gap)
        for pair in schedule(seed, gap):
            words.extend(pair)
    return (' '.join(map(str, words))+'\n').encode()


def build(root, mode, stamps):
    def patch(cu, header, directory, alternate):
        base.ref.patch('8')(cu, header, directory, alternate)
        check(e.source_hash(root/mode) == stamps['8_'+mode], 'historical source drift')
        src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
        src.write_text(e.opening.replace(src, src.read_text(), '#include "../reference/relay.cpp"',
                                         (HERE/'readout.cpp').read_text()))
    return e.opening.build(root, mode, e.HERE/'probe.cpp', customize=patch)


def collect(exe, archive):
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        path = Path(tmp)/'frame'
        child = subprocess.run([exe, path], input=message(archive),
                               capture_output=True, timeout=300)
        check(child.returncode == 0, 'native pause observer failed')
        hashes = [e.digest(path.with_suffix(k).read_bytes()) for k in ('.entry', '.entry.prior')]
        raw = (' '.join(hashes)+'\n').encode()+child.stdout
        base.verify(raw, archive)
        return raw


def receipt(archives, sources, transcript):
    check(len(archives) == 4 and set(sources) == {'main', 'alt'}
          and len(set(sources.values())) == 2, 'two builds and all entries required')
    return dict(plan_sha256=PLAN, selection_sha256=PIN, reference_sha256=base.REFERENCE,
                readout_sha256=e.digest((HERE/'readout.cpp').read_bytes()), sources=sources,
                schedules_sha256=e.digest(b''.join(map(message, archives))),
                transcript_sha256=transcript)


def observe(work, workers=2):
    work = base.private(work, True)
    check(1 <= workers <= 4, 'worker count')
    selection()
    archives, stamps = base.anchors()
    sources, first = {}, []
    for mode in ('main', 'alt'):
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            exe = build(Path(tmp), mode, stamps)
            sources[mode] = e.source_hash(exe)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, raw in enumerate(pool.map(lambda row: collect(exe, row), archives)):
                    if mode == 'main':
                        first.append(raw)
                        base.write(work/f'{i}.trace', raw)
                    else:
                        check(raw == first[i], 'native build disagreement')
                    print(mode, i+1, 'of', len(archives), 'verified', flush=True)
    meta = receipt(archives, sources, e.digest(b''.join(first)))
    base.write(work/'receipt.json', e.emit(meta))


def read(work):
    work = base.private(work)
    archives, _ = base.anchors()
    def load(name):
        path = work/name
        check(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
              and not path.stat().st_mode & 0o077, 'missing private file')
        return path.read_bytes()
    records = [load(f'{i}.trace') for i in range(len(archives))]
    raw = load('receipt.json')
    meta = receipt(archives, json.loads(raw)['sources'], e.digest(b''.join(records)))
    check(raw == e.emit(meta), 'transcript drift')
    return meta, [(a, base.verify(v, a)) for a, v in zip(archives, records, strict=True)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='fresh private folder outside the checkout')
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    observe(args.work, args.workers)
