"""Reproduce the original focus archive on a busy runner with a per-process deadline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from . import run as f
from ...own.native import private_work
from ...... import native as parentage

n, check = parentage.n, parentage.check
a, d5, PARENTS = n.a, n.d5, n.PARENTS


# Keep the original transmission and parentage readers frozen. Retain all
# the historical capture checks here as well as an exact fork-tape digest.
def capture(exe, base, row, reference, *, timeout=360):
    check(type(timeout) is int and timeout > 0, "positive replay timeout required")
    seed = int(row['seed'])
    job = subprocess.run([exe, str(seed), base], capture_output=True, text=True, timeout=timeout)
    check(job.returncode == 0, f'{exe.name} {seed} {job.stderr}')
    check(list(map(int, job.stdout.split())) == [int(row[k]) for k in a.COUNTERS], 'archived counts')

    def read(name):
        return base.with_suffix('.'+name).read_bytes()

    for name in d5.FRAMES:
        check(sha256(read(name)).hexdigest() == row[name.replace('.', '_')+'_sha256'],
              f'{seed} archived frame drift at {name}')
    parents, cohorts, flow = read('parents'), read('cohorts'), read('flow')
    check(sha256(parents).hexdigest() == reference['parents_sha256'], 'parent transcript')
    roster = list(a.samples(cohorts.decode('ascii')))
    check([(s[0], s[1]) for s in roster] == a.schedule(row), 'cohort timing')
    births = [tuple(map(int, line.split()[1:4])) for line in flow.splitlines() if line.startswith(b'B ')]
    expected = [r[2:] for r in PARENTS.iter_unpack(parents) if r[0] > 57600]
    check(births == expected and len(births) == int(row['normal_births']), 'birth coverage')
    for code, names in ((b'E ', ('entry',)), (b'L ', ('last', 'endpoint'))):
        ids = [int(x.split()[1]) for x in flow.splitlines() if x.startswith(code)]
        living = [uid for label, _, people, *_ in roster if label in names for uid, _, _ in people]
        check(ids == (living if int(row['active']) else []), 'endpoint membership')
    return flow, cohorts


def build(work, mode, timeout):
    ref = json.loads(d5.RESULT.read_bytes())
    check(ref['panel_sha256'] == f.digest(d5.PANEL.read_bytes()), 'archived panel')
    seed = f.m.FOCUS
    original = json.loads((f.m.HERE/'summary.json').read_bytes())
    row, = [x for x in d5.assignments() if int(x['seed']) == seed]
    reference, = [r for r in ref['rows'] if r['seed'] == seed]
    data = json.loads((n.HERE/'data'/f'{seed}.json').read_bytes())
    with tempfile.TemporaryDirectory(dir=work) as build_dir, tempfile.TemporaryDirectory(dir=work) as tmp:
        exe = n.opening.build(Path(build_dir), mode, a.HERE/'depth.cpp', customize=parentage.patch)
        identity = a.source(exe)
        check(identity == original['sources'][mode], 'different native source')
        base = Path(tmp)/'archive'
        flow, _ = capture(exe, base, row, reference, timeout=timeout)
        check(f.digest(flow) == data['native_sha256'], 'transmission drift')
        tape = base.with_suffix('.forks')
        check(f.digest(tape.read_bytes()) == f.PIN == original['archives'][str(seed)]['sha256'],
              'decision archive drift')
        dest = work/mode
        dest.mkdir(mode=0o700)
        (dest/'sources').write_text(identity+'\n')
        tape.replace(dest/f'{seed}.forks')
    print(mode, 'archived frames, sources, parentage, transmissions and individual probes matched', flush=True)


def reproduce(work, timeout):
    check(type(timeout) is int and timeout > 0, 'positive replay timeout required')
    work = private_work(work, empty=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(build, work, mode, timeout) for mode in d5.MODES]
        for job in jobs:
            job.result()
    check(f.digest(f.m.first.paired(work, str(f.m.FOCUS)+'.forks')) == f.PIN, 'different builds')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='fresh private external directory')
    cli.add_argument('--timeout', type=int, default=2400, help='seconds per historical observer')
    args = cli.parse_args()
    reproduce(args.work, args.timeout)
