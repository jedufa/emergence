"""One historical development per UID and build. Fork all five stocks from that entry."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import subprocess
import tempfile
import time

from ..ecology import run as e
from ..reversal import census

HERE = Path(__file__).resolve().parent
DATA = census.HERE/'data'
STOCKS = ('abundant', '8', '16', '32', '64')
PIN = {'level': '0521eccb77e9ad858a69abf1d31753b4ecbea421e001f7e21e416602445c0021',
       'order': '618ff3a955b7f182f7e1b958392f61da1fb99f41ef1a324b790261ab8778f8b0'}
check, digest, emit = e.check, e.digest, e.emit


def assignments():
    groups = census.assignments()
    rows, selected, alternate = {}, [], set()
    for family, n in zip(census.FAMILIES, (70, 58), strict=True):
        name = family+'.jsonl'
        check(digest((DATA/name).read_bytes()) == PIN[family], 'archived census digest')
        for mode in census.BUILDS:
            check((DATA/f'{mode}-{family}.sha256').read_text() == f'{PIN[family]}  {name}\n',
                  'census build disagreement')
        rows[family] = census.read(DATA, family, groups)
        sample = [r for r in rows[family] if r['capture'] is not None]
        check(len(sample) == n, 'sampled count')
        selected.extend(sample)
        alternate.update(r['seed'] for r in sample[::4])
    check(len(alternate) == 33, 'alternate subset')
    return rows, selected, alternate


def customize(cu, header, directory, alternate):
    e.customize(cu, header, directory, alternate)
    src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
    replace = e.opening.replace
    text = replace(src, src.read_text(), 'constexpr int entry_tick=57600;',
                   '#include "stock.hpp"\nint target_stock;\nconstexpr int entry_tick=57600;')
    text = replace(src, text, 'field<std::uint16_t>(w.row,kResourceOffset)[site]=512;',
                   'field<std::uint16_t>(w.row,kResourceOffset)[site]='
                   'target_stock ? supply(w,site,target_stock) : 512;')
    text = replace(src, text, 'live_score.stock>=7',
                   '(target_stock ? live_score.stock==target_stock : live_score.stock>=7)')
    text = replace(src, text, 'void living_probe(Arena& z,const RosterSample& parent) {',
                   'void one_stock(Arena& z,const RosterSample& parent) {')
    src.write_text(text + r'''
void living_probe(Arena& source,const RosterSample& parent) {
    for (int level:{0,8,16,32,64}) {
        target_stock=level;
        auto initial=std::make_unique<Arena>(source);
        std::cout<<"stock "<<level<<'\n';
        one_stock(*initial,parent);
    }
}
''')


def message(row):
    seed = row['seed']
    a, b, sign, pairs = e.schedule(seed)
    uid = int(row['capture']['agent'])
    packet = f'{uid} {a} {b} {sign}\n'+''.join(f'{x} {y}\n' for x, y in pairs)
    return (str(seed)+' '+packet*len(STOCKS)).encode()


def verify(raw, archive, frame, prior):
    meta, cap, roster, *lines = raw.decode('ascii').splitlines()
    result = dict(zip(e.late.early.META, map(int, meta.split(',')), strict=True))
    result.update(capture=dict(zip(e.late.early.CAP, cap.split(','), strict=True)),
                  roster=[list(map(int, x.split(':'))) for x in roster.split()],
                  frame_sha256=frame, prior_sha256=prior)
    check(result == archive, 'historical census or entry mismatch')
    sections = {}
    for line in lines:
        if line.startswith('stock '):
            level = line.split()[1]
            name = 'abundant' if level == '0' else level
            check(name not in sections, 'duplicate stock')
            sections[name] = []
        else:
            sections[name].append(line)
    check(tuple(sections) == STOCKS, 'stock coverage')
    check(len({body[0] for body in sections.values()}) == 1, 'entry state differs by stock')
    return sections


def read(folder, row):
    body = gzip.decompress((folder/f"{row['seed']}.gz").read_bytes())
    header, raw = body.split(b'\n', 1)
    frame, prior, expected = header.decode().split()
    check(digest(raw) == expected, 'damaged native transcript')
    return expected, verify(raw, row, frame, prior)


def collect(exe, work, dest, row):
    seed = row['seed']
    path = dest/f'{seed}.gz'
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=work) as scratch:
            frame = Path(scratch)/'world'
            result = subprocess.run([exe, frame], input=message(row), capture_output=True, timeout=300)
            check(result.returncode == 0, f'{exe.name} {seed} {result.stderr.decode()}')
            raw = result.stdout
            state = digest(frame.with_suffix('.entry').read_bytes())
            prior = digest(frame.with_suffix('.entry.prior').read_bytes())
            verify(raw, row, state, prior)
            body = f'{state} {prior} {digest(raw)}\n'.encode() + raw
            census.save(path, gzip.compress(body, compresslevel=1, mtime=0))
    read(dest, row)
    if exe.name == 'alt':
        check(gzip.decompress(path.read_bytes()) ==
              gzip.decompress((work/'main'/path.name).read_bytes()), f'build mismatch {seed}')
    return seed


def run(work, mode, selected, jobs):
    dest = work/mode
    dest.mkdir(exist_ok=True)
    source = e.HERE/'probe.cpp'
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=work) as tmp, ThreadPoolExecutor(jobs) as pool:
        exe = e.opening.build(Path(tmp), mode, source, customize=customize)
        stamp = census.stamp(exe, mode, source, ['census.py', '../living/PLAN.md',
                             '../living/native.py', '../ecology/run.py', '../longitudinal/run.py'])
        census.save(dest/'sources', stamp)
        futures = {pool.submit(collect, exe, work, dest, r): r['seed'] for r in selected}
        try:
            for n, task in enumerate(as_completed(futures), 1):
                seed = task.result()
                if n in (1, 33, len(selected)) or n % 8 == 0:
                    print(mode, n, '/', len(selected), seed, round(time.monotonic()-start, 1),
                          's', flush=True)
        except BaseException:
            for task in futures:
                task.cancel()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--jobs', choices=range(1, 5), type=int, default=4)
    parser.add_argument('--all', action='store_true', help='also replay the other 95 alternate cases')
    args = parser.parse_args()
    work = args.work.resolve()
    check(work.is_dir() and not work.is_relative_to(e.REPO), 'private work directory required')
    _, selected, alternate = assignments()
    run(work, 'main', selected, args.jobs)
    subset = [r for r in selected if r['seed'] in alternate]
    run(work, 'alt', subset, args.jobs)
    if args.all:
        run(work, 'alt', [r for r in selected if r['seed'] not in alternate], args.jobs)


if __name__ == '__main__':
    main()
