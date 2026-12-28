"""Exact re-observation of populated reversal origins. Private cache only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import subprocess
import tempfile
import time

from ..reversal import census
from ..reversal_review import development as dev, run as review

HERE = Path(__file__).resolve().parent
DATA = census.HERE / 'data'
check, emit, digest, save = census.check, census.emit, census.digest, census.save
EXPECTED = {'level': (70, 18620), 'order': (58, 15595)}


def panel():
    result = {}
    groups = census.assignments()
    for family in census.FAMILIES:
        _, records, hashes = review.load(family, DATA)
        rows = census.read(DATA, family, groups)
        for mode in census.BUILDS:
            expected = f"{hashes['census_sha256']}  {family}.jsonl\n"
            check((DATA/f'{mode}-{family}.sha256').read_text() == expected, 'baseline build receipt')
        check((sum(bool(r['roster']) for r in rows), sum(r['eligible'] for r in rows)) ==
              EXPECTED[family], 'frozen sample count')
        for row in rows:
            seed = row['seed']
            archived, assay = records[seed]
            check(seed not in result and row == archived, 'origin drift')
            result[seed] = family, row, assay
    return result


def cache_file(folder, seed):
    return folder / f'{seed}.txt.gz'


def check_frame(raw, row, frame=None, prior=None):
    observed, evidence = dev.reconstruct(raw, frame or row['frame_sha256'], prior or row['prior_sha256'])
    check(emit(observed) == emit(row), f"census, chosen capture or frame drift {row['seed']}")
    return dict(seed=row['seed'], raw_sha256=evidence['raw_sha256'], census_sha256=digest(emit(row)),
                frame_sha256=observed['frame_sha256'], prior_sha256=observed['prior_sha256'])


def replay(exe, folder, row):
    seed = row['seed']
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'frame'
        raw = subprocess.check_output([exe, path], input=f'{seed}\n'.encode(), stderr=subprocess.PIPE)
        frame = digest(path.with_suffix('.end').read_bytes())
        prior = digest(path.with_suffix('.end.prior').read_bytes())
    proof = check_frame(raw, row, frame, prior)
    cache = cache_file(folder, seed)
    if exe.name == 'main':
        save(cache, gzip.compress(raw, compresslevel=3, mtime=0))
    check(gzip.decompress(cache.read_bytes()) == raw, 'native roster mismatch')
    return proof


def run(folder, mode, jobs):
    check(1 <= jobs <= 4, 'worker count')
    selection = [r for _, r, _ in panel().values() if r['roster']]
    folder.mkdir(parents=True, exist_ok=True)
    source = dev.HERE/'replay.cpp'
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = dev.stress.driver.old.opening.build(Path(work), mode, source, customize=dev.stress.customize)
        stamp = census.stamp(exe, mode, source, ('../reversal_review/development.py',
                                                '../rosters/PLAN.md', '../rosters/capture.py'))
        save(folder/f'{mode}.sources', stamp)
        futures = {pool.submit(replay, exe, folder, row): row['seed'] for row in selection}
        done = {}
        try:
            for task in as_completed(futures):
                done[futures[task]] = task.result()
                if len(done) % 4 == 0:
                    print(mode, len(done), '/', len(selection), round(time.monotonic()-start, 1),
                          's', flush=True)
        except BaseException:
            for task in futures:
                task.cancel()
            raise
    proof = b''.join(emit(done[r['seed']]) for r in selection)
    if mode == 'alt':
        check((folder/'main.jsonl').read_bytes() == proof, 'development receipts disagree')
    save(folder/f'{mode}.jsonl', proof)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--mode', choices=census.BUILDS, required=True)
    cli.add_argument('--jobs', type=int, default=4)
    args = cli.parse_args()
    run(args.folder, args.mode, args.jobs)
