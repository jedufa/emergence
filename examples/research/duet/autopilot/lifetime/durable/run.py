"""Test on-disk recovery of the archived CPU recurrence route."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import select
import signal
from struct import Struct
import subprocess
import tempfile

from examples.research.duet.experience.duplication.recurrence import stress
from examples.research.duet.experience.duplication.delay.run import save

HERE = Path(__file__).resolve().parent
REPO = stress.driver.old.opening.REPO
PANEL = stress.HERE/'data/panel.csv'
RESULT = HERE/'results.json'
MODES = ('main', 'alt')
COUNTS = ('ticks', 'decisions', 'births', 'paid', 'replay_checks', 'normal_ticks',
          'normal_decisions', 'normal_births', 'normal_paid', 'normal_active')
FRAMES = ('prefix', 'entry', 'entry.prior', 'normal', 'normal.prior')
# Same-build, local checkpoints. The digest guards against accidental corruption.
ENVELOPE = Struct('<8sIII32s32s')
NATIVE = Struct('<7I2q')
MAX_BYTES = 4 << 20


def require(ok, label):
    if not ok:
        raise ValueError(label)


def assignments():
    with PANEL.open() as stream:
        rows = list(csv.DictReader(stream))
    survivors = [r for r in rows if int(r['normal_active'])]
    require(len(survivors) == 1 and survivors[0]['seed'] == '2937091394', 'survivor')
    require(rows[0]['seed'] == '2936001787' and rows[0]['active'] == '0', 'early loss')
    selected = [rows[0]] + [r for r in rows if int(r['connected'])][:15] + survivors
    require(len({r['seed'] for r in selected}) == 17, 'fixture selection')
    return selected


def fingerprint(exe):
    """Pin the exact transformed sources compiled in the disposable build."""
    root = exe.parent/(exe.name+'-source')
    src = HERE.relative_to(REPO)/'check.cpp'
    names = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', src],
                                    cwd=root, text=True).replace('\\\n', ' ').split()[1:]
    paths = {(root/name).resolve().relative_to(root) for name in names}
    paths.update((HERE/name).relative_to(REPO) for name in ('run.py', 'PLAN.md'))
    manifest = ''.join(f'{sha256((root/p).read_bytes()).hexdigest()}  {p}\n' for p in sorted(paths))
    return sha256(manifest.encode()).digest()


def envelope(seed, stage, source, binary):
    require(stage in (1, 2, 3) and len(source) == len(binary) == 32, 'checkpoint identity')
    return ENVELOPE.pack(b'DUET-D5C', 1, seed, stage, source, binary)


def publish(path, header, body):
    """Atomically publish a complete file before the worker can be killed."""
    private = path.with_suffix('.partial')
    with private.open('xb') as f:
        f.write(header)
        f.write(body)
        f.write(sha256(header+body).digest())
        f.flush()
        os.fsync(f.fileno())
    private.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def restore(path, seed, stage, source, binary):
    with path.open('rb') as f:
        packet = f.read(MAX_BYTES+1)
    require(ENVELOPE.size+NATIVE.size+32 <= len(packet) <= MAX_BYTES, 'checkpoint length')
    require(packet[:ENVELOPE.size] == envelope(seed, stage, source, binary), 'checkpoint identity')
    require(sha256(packet[:-32]).digest() == packet[-32:], 'checkpoint integrity')
    body = packet[ENVELOPE.size:-32]
    *fields, block, tick = NATIVE.unpack_from(body)
    require(fields == [0x35435544, 1, seed, stage, 2400, 24, 14400], 'native identity')
    require(tick == block*2400 and (2 <= block <= 22 if stage == 1 else block == 21+stage),
            'checkpoint position')
    return body


def worker(exe, base, seed, stage, interrupt, identity):
    # The binary receives no checkpoint path or control state.
    # A successor receives only the validated image read back from disk.
    args = [exe, base, str(seed), str(stage), str(int(interrupt))]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as proc:
        try:
            if stage:
                body = restore(base/f'checkpoint{stage}', seed, stage, *identity)
                proc.stdin.write(body)
                proc.stdin.flush()
            if not select.select([proc.stdout], [], [], 180)[0]:
                raise TimeoutError(f'worker {seed} stage {stage}')
            line = proc.stdout.readline()
            if line == f'ready {stage+1}\n'.encode() and interrupt and stage < 3:
                n = stage+1
                raw = base/f'.state{n}'
                publish(base/f'checkpoint{n}', envelope(seed, n, *identity), raw.read_bytes())
                raw.unlink()
                proc.kill()
                require(proc.wait(timeout=10) == -signal.SIGKILL, 'process loss')
                return None
            if proc.wait(timeout=10) != 0:
                raise RuntimeError(f'{exe.name} {seed} {stage} {proc.stderr.read().decode()}')
            parts = line.decode().split()
            require(parts[:1] == ['done'], 'worker status')
            return dict(zip(COUNTS, map(int, parts[1:]), strict=True))
        finally:
            if proc.poll() is None:
                proc.kill()


def check_rejections(directory, seed, identity):
    original = directory/'checkpoint1'
    packet = original.read_bytes()
    source, binary = identity
    damaged = directory/'invalid'
    damaged.write_bytes(packet[:-33]+bytes([packet[-33] ^ 1])+packet[-32:])
    short = directory/'short'
    short.write_bytes(packet[:-1])
    for file, key, stage, src, exe in (
            (damaged, seed, 1, source, binary), (short, seed, 1, source, binary),
            (original, seed+1, 1, source, binary), (original, seed, 2, source, binary),
            (original, seed, 1, bytes(32), binary), (original, seed, 1, source, bytes(32))):
        try:
            restore(file, key, stage, src, exe)
        except ValueError:
            continue
        raise AssertionError('bad checkpoint accepted')


def fixture(exe, identity, row):
    seed = int(row['seed'])
    n = 3 if int(row['active']) else 0
    expected = {key: int(row[key]) for key in COUNTS}
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        whole, split = Path(tmp)/'control', Path(tmp)/'split'
        whole.mkdir()
        split.mkdir()
        require(worker(exe, whole, seed, 0, False, identity) == expected, 'control counts')
        for stage in range(n+1):
            result = worker(exe, split, seed, stage, True, identity)
            require(result == (expected if stage == n else None), 'restart counts')
        if n:
            check_rejections(split, seed, identity)

        def compare(name):
            ref = (whole/('.'+name)).read_bytes()
            require(ref == (split/('.'+name)).read_bytes(), f'{seed} {name} mismatch')
            return ref

        for name in FRAMES:
            digest = sha256(compare(name)).hexdigest()
            require(digest == row[name.replace('.', '_')+'_sha256'], f'{seed} {name} archive drift')
        # The ordered pedigree is output only. Each new process starts a separate file.
        parents = (whole/'.parents0').read_bytes()
        require(len(parents) == 40*(expected['births']+expected['normal_births']) and
                parents == b''.join((split/f'.parents{i}').read_bytes() for i in range(n+1)),
                f'{seed} birth transcript mismatch')
        joins = []
        for i in range(1, n+1):
            state = (whole/f'.state{i}').read_bytes()
            require(state == restore(split/f'checkpoint{i}', seed, i, *identity) ==
                    (split/f'.loaded{i}').read_bytes(), f'{seed} state {i} mismatch')
            tick, live, births, memory = map(int, compare(f'join{i}').split())
            decisions = compare(f'next{i}')
            require(len(decisions) == 16+28*live and int.from_bytes(decisions[:8], 'little') == tick,
                    'next decision census')
            joins.append(dict(tick=tick, live=live, newborns=births, active_memory=memory,
                              state_sha256=sha256(state).hexdigest(),
                              next_sha256=sha256(decisions).hexdigest()))
        print(exe.name, seed, len(joins), 'restarts, archive matched', flush=True)
        return dict(seed=seed, **expected, joins=joins, parents_sha256=sha256(parents).hexdigest(),
                    end_sha256=sha256(compare('state4')).hexdigest())


def run(mode, work, rows):
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        exe = stress.driver.old.opening.build(Path(tmp), mode, HERE/'check.cpp', customize=stress.customize)
        identity = fingerprint(exe), sha256(exe.read_bytes()).digest()
        return identity[0].hex(), [fixture(exe, identity, row) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True, help='existing disk directory outside checkout')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--record', action='store_true')
    mode.add_argument('--smoke', action='store_true', help='early loss and first living fixture only')
    args = parser.parse_args()
    require(args.work.is_dir() and not args.work.resolve().is_relative_to(REPO), 'work directory')
    rows = assignments()
    if args.smoke:
        rows = rows[:2]
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = [task.result() for task in [pool.submit(run, m, args.work, rows) for m in MODES]]
    require(a[0] != b[0] and a[1] == b[1], 'build mismatch or missing alternate build')
    summary = dict(panel_sha256=sha256(PANEL.read_bytes()).hexdigest(),
                   sources=dict(main=a[0], alt=b[0]), rows=a[1])
    text = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        save(RESULT, text)
    elif not args.smoke:
        require(text == RESULT.read_bytes(), 'result drift')
    print(f'{2*sum(len(r["joins"]) for r in a[1])} SIGKILL recoveries across both builds')


if __name__ == '__main__':
    main()
