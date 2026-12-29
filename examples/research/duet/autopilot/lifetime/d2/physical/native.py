"""Reproduce the four historical entries and exercise the locked tables on copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ...reference import run as ref

e, check = ref.e, ref.check
HERE = Path(__file__).resolve().parent
ROOT = e.HERE.parent/'d2'
SELECTED = ROOT/'bit/selected.json'
PIN = 'df50b6d6b8b699a7b717cb70596c9eda65f11c729616eaf269f1bd0a3bd19867'
REFERENCE = 'a1e86449a1d7161a12e65505095c92a383155bfb20a09e1a67345233b0c3203d'
PLAN = '858dac45a809906aadd69b34fa6ce35bdf8f78f25a5ebee454671e210552962e'
KEY = 'duet.d2.physical.v1'
ARMS = ('full', 'additive', 'frozen', 'scrambled', 'nonpositive', 'inverted')
FAMILIES = {'single': (20, 28), 'double': (16, 32)}
PAIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def selection():
    raw = SELECTED.read_bytes()
    check(e.digest(raw) == PIN and e.digest((HERE/'PLAN.md').read_bytes()) == PLAN, 'selection or plan')
    pairs = json.loads(raw)
    check(pairs == dict(full=dict(A=6, T=100), additive=dict(A=7, T=102)), 'table drift')
    return pairs


def schedule(seed, family):
    check(family in FAMILIES, 'family')
    repeat = 1 if family == 'single' else 2
    result = []
    for packet in range(16//repeat):
        order = sorted(range(4), key=lambda k: (e.digest(
            f'{KEY}/{family}/{seed}/{packet}/{k}'.encode()), k))
        result.extend(PAIRS[k] for k in order for _ in range(repeat))
    check(len(result) == 64, 'horizon')
    return result


def message(archive):
    selected = selection()
    codes = [selected[k][label] for k in ARMS[:2] for label in ('A', 'T')]
    seed = archive['seed']
    words = [seed, int(archive['capture']['agent']), *codes]
    for name, durations in FAMILIES.items():
        words.extend(durations)
        for pair in schedule(seed, name):
            words.extend(pair)
    return (' '.join(map(str, words))+'\n').encode()


def anchors():
    selection()
    check(e.digest((ref.HERE/'data/summary.json').read_bytes()) == REFERENCE, 'reference receipt')
    historical = ref.verify()
    return e.assignments(), historical['builds']


def build(root, mode, stamps):
    def patch(cu, header, directory, alternate):
        ref.patch('8')(cu, header, directory, alternate)
        check(e.source_hash(root/mode) == stamps['8_'+mode], 'historical source drift')
        src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
        src.write_text(e.opening.replace(src, src.read_text(), '#include "../reference/relay.cpp"',
                                         (HERE/'readout.cpp').read_text()))
    return e.opening.build(root, mode, e.HERE/'probe.cpp', customize=patch)


def verify(raw, archive):
    hashes, meta, cap, roster, *lines = raw.decode('ascii').splitlines()
    frame, prior = hashes.split()
    original = dict(zip(e.late.early.META, map(int, meta.split(',')), strict=True))
    original.update(capture=dict(zip(e.late.early.CAP, cap.split(','), strict=True)),
                    roster=[list(map(int, x.split(':'))) for x in roster.split()],
                    frame_sha256=frame, prior_sha256=prior)
    check(original == archive, 'historical census, frame, capture or prior')
    return lines


def collect(exe, archive):
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        base = Path(tmp)/'frame'
        child = subprocess.run([exe, base], input=message(archive),
                               capture_output=True, timeout=300)
        check(child.returncode == 0, 'isolated native probe failed')
        hashes = [e.digest(base.with_suffix(k).read_bytes()) for k in ('.entry', '.entry.prior')]
        raw = (' '.join(hashes)+'\n').encode()+child.stdout
        verify(raw, archive)
        return raw


def private(work, empty=False):
    folder = Path(work).resolve()
    check(folder.is_dir() and not folder.is_relative_to(e.REPO) and
          folder.stat().st_uid == os.getuid() and not folder.stat().st_mode & 0o077,
          'private external folder')
    check(not empty or not any(folder.iterdir()), 'fresh directory required')
    return folder


def write(path, raw):
    with path.open('xb') as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)


def receipt(archives, sources, records):
    check(len(archives) == len(records) == 4 and set(sources) == {'main', 'alt'}
          and len(set(sources.values())) == 2, 'two builds and all entries required')
    return dict(plan_sha256=PLAN, selection_sha256=PIN, reference_sha256=REFERENCE,
                readout_sha256=e.digest((HERE/'readout.cpp').read_bytes()), sources=sources,
                schedules_sha256=e.digest(b''.join(map(message, archives))),
                transcript_sha256=e.digest(b''.join(records)))


def observe(work, workers=2):
    work = private(work, True)
    check(1 <= workers <= 4, 'worker count')
    archives, stamps = anchors()
    sources, first = {}, []
    for mode in ('main', 'alt'):
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            exe = build(Path(tmp), mode, stamps)
            sources[mode] = e.source_hash(exe)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, raw in enumerate(pool.map(lambda row: collect(exe, row), archives)):
                    if mode == 'main':
                        first.append(raw)
                        write(work/f'{i}.trace', raw)
                    else:
                        check(raw == first[i], 'native build disagreement')
                    print(mode, i+1, 'of', len(archives), 'verified', flush=True)
    write(work/'receipt.json', e.emit(receipt(archives, sources, first)))


def read(work):
    work = private(work)
    archives, _ = anchors()
    def load(name):
        path = work/name
        check(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
              and not path.stat().st_mode & 0o077, 'missing private file')
        return path.read_bytes()
    records = [load(f'{i}.trace') for i in range(len(archives))]
    raw = load('receipt.json')
    meta = receipt(archives, json.loads(raw)['sources'], records)
    check(raw == e.emit(meta), 'transcript drift')
    return meta, [(a, verify(v, a)) for a, v in zip(archives, records, strict=True)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='fresh private folder outside the checkout')
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    observe(args.work, args.workers)
