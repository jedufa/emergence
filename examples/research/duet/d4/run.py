"""Unfiltered CPU reference cohorts. All mutable output stays outside Git."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import os
import shutil
import subprocess
from struct import pack
from threading import Timer
import time

from ..autopilot.lifetime.durable import run as durable
from .build import build, HERE, REPO
from .review import ARMS, assist, require, review

STATES = ('prefix', 'entry', 'entry.prior', 'normal', 'normal.prior', 'state1', 'state3', 'state4')
CHECKPOINTS = {1: 'state1', 3: 'state3'}
DEFAULT_CHALLENGE_RISK = 384
DEFAULT_DEVELOPMENT_RISK = 144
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


def _binding(directory, stage):
    """Bind all earlier immutable evidence to a resumable save."""
    paths = [directory/'prefix']
    if stage == 3:
        paths.append(directory/'state1.sealed')
    require(all(p.is_file() for p in paths), 'missing checkpoint history')
    return b'D4JOIN02' + b''.join(bytes.fromhex(digest(p)) for p in paths)


def restore(directory, seed, stage, key):
    # The durable envelope binds the image to the exact local build. Its
    # native D4 payload additionally checks field, switches and schedule.
    file = directory/(CHECKPOINTS[stage]+'.sealed')
    header = durable.envelope(seed, stage, *key)
    require(len(header)+32 < file.stat().st_size <= durable.MAX_BYTES+4*256*72000,
            'checkpoint length')
    packet = file.read_bytes()
    require(packet.startswith(header) and sha256(packet[:-32]).digest() == packet[-32:],
            'checkpoint identity or integrity')
    binding = _binding(directory, stage)
    require(packet.startswith(binding, len(header)), 'checkpoint history')
    return packet[len(header)+len(binding):-32]


def _sync(path):
    with path.open('rb') as f:
        os.fsync(f.fileno())


def _seal(dest, seed, s, key, payload=None):
    name = CHECKPOINTS[s]
    body = (dest/name).read_bytes()
    if payload is not None:
        require(body == payload, 'loaded state drift')
    # A kill before publication leaves the preceding join authoritative.
    _sync(dest/'prefix')
    durable.publish(dest/(name+'.sealed'), durable.envelope(seed, s, *key),
                    _binding(dest, s)+body)
    require(restore(dest, seed, s, key) == body, 'disk readback')


def _launch(exe, dest, args, payload, key, *, on_join=None):
    seed, _, _, _, stage = args[:5]
    lines = []
    joins = set()
    with (dest/'errors').open('xb') as err, subprocess.Popen(
            [exe, dest, *map(str, args)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=err) as proc:
        timer = Timer(720, proc.kill)
        timer.start()
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
            for line in proc.stdout:
                if not line.startswith(b'join '):
                    lines.append(line)
                    continue
                s = int(line.split()[1])
                require(s in CHECKPOINTS and s >= stage and s not in joins, 'unexpected join')
                _seal(dest, seed, s, key, payload if s == stage else None)
                joins.add(s)
                if on_join:
                    on_join(s, proc)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
    return b''.join(lines), joins


def development_override(value):
    """Normalize scalar or block risks. The historical schedule needs no extra words."""
    values = [value]*24 if type(value) is int else value
    require(type(values) is list and len(values) == 24 and
            all(type(k) is int and 0 <= k <= 1024 for k in values),
            'development_risk must be one integer or 24 integers in 0..1024')
    return list(values) if any(k != DEFAULT_DEVELOPMENT_RISK for k in values) else []


def ecology_header(arm, field, period, geometry, rate, challenge_risk, development=()):
    """Keep archived headers intact and pin every nonstandard threshold at all stages."""
    i = ARMS.index(arm)
    version = 3 if challenge_risk != DEFAULT_CHALLENGE_RISK else (2 if geometry else 1)
    if development:
        version = 4
    options = [0xd4000001, version, field, i&1, (i>>1)&1, period]
    if version >= 2:
        options.extend((geometry, rate))
    if version >= 3:
        options.append(challenge_risk)
    options.extend(development)
    return pack(f'<{len(options)}I', *options)


def recover(exe, previous, dest, seed, arm, field, period=0, *, geometry=0, rate=8,
            challenge_risk=DEFAULT_CHALLENGE_RISK, development_risk=DEFAULT_DEVELOPMENT_RISK,
            on_join=None):
    """Continue an interrupted CPU assignment into a fresh attempt.

    Never open a partial native file or use the previous terminal output.
    If no checkpoint was published, restart the same assignment from birth.
    """
    require(previous.is_dir(), 'missing previous attempt')
    stage = max((s for s, name in CHECKPOINTS.items()
                 if (previous/(name+'.sealed')).exists()), default=0)
    return simulate(exe, dest, seed, arm, field, period, stage=stage,
                    parent=previous if stage else None, geometry=geometry, rate=rate,
                    challenge_risk=challenge_risk, development_risk=development_risk,
                    interrupted=True, on_join=on_join)


def simulate(exe, dest, seed, arm, field, period=0, *, parent=None, stage=0, branch=0,
             geometry=0, rate=8, challenge_risk=DEFAULT_CHALLENGE_RISK,
             development_risk=DEFAULT_DEVELOPMENT_RISK, interrupted=False, on_join=None):
    """Run one assignment. Diagnostic branches require a completed parent."""
    require((stage in CHECKPOINTS if parent else stage == 0) and
            (branch == 0 or (stage == 3 and branch in (1, 2) and not interrupted)),
            'unsupported continuation')
    require(type(geometry) is int and geometry in range(4) and
            (not geometry or arm in ('hidden','combined')) and type(rate) is int
            and 1 <= rate <= 72000 and (geometry >= 2 or rate == 8)
            and type(period) is int and 0 <= period <= 72000 and arm in ARMS
            and type(challenge_risk) is int and 0 <= challenge_risk <= 1024
            and all(type(x) is int and 0 <= x < 2**32 for x in (seed,field)), 'configuration')
    development = development_override(development_risk)
    require(not dest.resolve().is_relative_to(REPO), 'external workspace required')
    dest.mkdir(parents=True)
    key = identity(exe)
    payload = restore(parent, seed, stage, key) if parent else b''
    if parent:
        header = ecology_header(arm, field, period, geometry, rate, challenge_risk, development)
        require(payload.startswith(header), 'checkpoint ecology')
        shutil.copyfile(parent/'prefix', dest/'prefix')
        if stage == 3:
            body = restore(parent, seed, 1, key)
            (dest/'state1').write_bytes(body)
            _seal(dest, seed, 1, key)
            require(digest(dest/'state1.sealed') == digest(parent/'state1.sealed'), 'prior join')
    args = [seed, field, ARMS.index(arm), period, stage, branch, geometry, rate]
    if development or challenge_risk != DEFAULT_CHALLENGE_RISK:
        args.append(challenge_risk)
        args.extend(development)
    output, joins = _launch(exe, dest, args, payload, key, on_join=on_join)
    (dest/'output').write_bytes(output)
    lines = [line.split() for line in output.decode('ascii').splitlines()]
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
        expected = bool(stats['at4800' if s == 1 else 'entry_active'])
        require(path.is_file() == expected and (s in joins)==(expected and s>=stage),
                'save coverage')
        if expected:
            require(restore(dest, seed, s, key) == path.read_bytes(), 'terminal readback')
    frames = {name.replace('.', '_')+'_sha256': digest(dest/name) if (dest/name).is_file() else ''
              for name in STATES}
    for name in STATES:
        if name not in CHECKPOINTS.values():
            require((dest/name).is_file(), 'missing frame')
    if parent and not branch and not interrupted:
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
