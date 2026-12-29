"""Unfiltered CPU reference cohorts. All mutable output stays outside Git."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from ..autopilot.lifetime.durable import run as durable
from .build import build, HERE, REPO
from .review import ARMS, assist, require, review

STATES = ('prefix', 'entry', 'entry.prior', 'normal', 'normal.prior', 'state1', 'state3', 'state4')
CHECKPOINTS = {1: 'state1', 3: 'state3'}
COHORTS = ('pilot', 'discovery')  # historical panels for the original paired studies


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def emit(path, value):
    with path.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2)
        out.write('\n')


def table(path, rows):
    with path.open('x') as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def identity(exe):
    return tuple(bytes.fromhex(digest(p)) for p in (exe.with_suffix('.sources'), exe))


def restore(directory, seed, stage, key):
    # The durable envelope binds the image to the exact local build. Its
    # native D4 payload additionally checks field, switches and period.
    file = directory/(CHECKPOINTS[stage]+'.sealed')
    packet = file.read_bytes()
    header = durable.envelope(seed, stage, *key)
    require(len(header)+32 < len(packet) <= durable.MAX_BYTES+4*256*72000, 'checkpoint length')
    require(packet.startswith(header) and sha256(packet[:-32]).digest() == packet[-32:],
            'checkpoint identity or integrity')
    return packet[len(header):-32]


def simulate(exe, dest, seed, arm, field, period=0, *, parent=None, stage=0, branch=0):
    """Run a new process. Restore only a completed local save from this binary."""
    require((stage in CHECKPOINTS if parent else stage == 0) and
            (branch == 0 or (stage == 3 and branch in (1, 2))), 'unsupported continuation')
    dest.mkdir(parents=True)
    key = identity(exe)
    payload = restore(parent, seed, stage, key) if parent else b''
    args = [seed, field, ARMS.index(arm), period, stage, branch]
    with (dest/'errors').open('xb') as err:
        proc = subprocess.run([exe, dest, *map(str, args)], input=payload, stdout=subprocess.PIPE,
                              stderr=err, timeout=360, check=True)
    (dest/'output').write_bytes(proc.stdout)
    lines = [line.split() for line in proc.stdout.decode('ascii').splitlines()]
    stats = {k: int(v) for k, v in lines}
    require(len(stats) == len(lines) and sum(stats[k] for k in
            'rest move1 move2 move3 move4 gathers attack_attempts'.split()) == stats['decisions'], 'actions')
    require(stats['gathers'] == stats['good']+stats['bad']+stats['empty']
            and stats['after_bad'] <= stats['negative_experiences'] <= stats['bad']
            and stats['entry_active'] <= 512 and stats['max_active'] <= 512
            and (not stats['active'] or stats['ticks'] == 72000)
            and max(0, stats['ticks']-57600) == stats['challenge_ticks'], 'physical counters')
    for s, name in CHECKPOINTS.items():
        path = dest/name
        expected = s >= stage and bool(stats['at4800' if s == 1 else 'entry_active'])
        require(path.is_file() == expected, 'save coverage')
        if expected:
            body = path.read_bytes()
            if s == stage:
                require(body == payload, 'loaded state drift')
            durable.publish(dest/(name+'.sealed'), durable.envelope(seed, s, *key), body)
            require(restore(dest, seed, s, key) == body, 'disk readback')
    frames = {name.replace('.', '_')+'_sha256': digest(dest/name) if (dest/name).is_file() else ''
              for name in STATES}
    for name in STATES:
        if name not in CHECKPOINTS.values() and not (name == 'prefix' and stage):
            require((dest/name).is_file(), 'missing frame')
    if parent and not branch:
        for name in ('output', 'entry', 'entry.prior', 'normal', 'normal.prior', 'state4'):
            require(digest(dest/name) == digest(parent/name), 'restart mismatch '+name)
    return dict(seed=seed, arm=arm, field=field, **stats, **frames)


def panel(work, cohort, mode, jobs):
    require(cohort in (*COHORTS, 'replication') and not work.is_relative_to(REPO), 'external work and active panel only')
    folder = HERE/'reservations'/cohort
    spec = assist.load(folder/'spec.json')
    manifest = assist.verify(folder, spec)
    require(tuple(spec['arms']) == ARMS and spec['name'] == 'd4-'+cohort, 'cohort')
    with (folder/'assignments.csv').open() as src:
        plan = list(csv.DictReader(src))
    work.mkdir(parents=True)
    start = time.monotonic()
    exe = build(work, mode)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    emit(work/'receipt.json', dict(revision=revision, manifest=manifest, mode=mode,
         driver=digest(Path(__file__)), sources=digest(exe.with_suffix('.sources')),
         binary=digest(exe), jobs=jobs, compiler=subprocess.check_output(
             ['g++', '-dumpfullversion'], text=True).strip()))
    running = time.monotonic()

    def one(row):
        seed, name = int(row['seed']), row['arm']
        return simulate(exe, work/f'{seed}-{name}', seed, name, int(row['field']))

    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, row in enumerate(pool.map(one, plan), 1):
            rows.append(row)
            if i % 8 == 0:
                print(mode, i, '/', len(plan), round(time.monotonic()-running, 2), flush=True)
    table(work/'results.csv', rows)
    audited = review(folder/'assignments.csv', work/'results.csv')
    emit(work/'review.json', audited)
    end = time.monotonic()
    emit(work/'elapsed.json', dict(build=running-start, execution_and_audit=end-running,
         ticks=sum(r['ticks'] for r in rows), decisions=sum(r['decisions'] for r in rows)))
    print('audited', audited['results_sha256'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=(*COHORTS, 'replication'))
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=6)
    args = cli.parse_args()
    panel(args.work.resolve(), args.cohort, args.mode, args.jobs)
