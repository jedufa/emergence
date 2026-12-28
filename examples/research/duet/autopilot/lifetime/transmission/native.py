"""Replay both historical CPU builds with controller copy labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from ..ancestry import run as a
from ..ancestry.pedigree import PARENTS, check

HERE = Path(__file__).resolve().parent
d5 = a.d5
opening = d5.stress.driver.old.opening


def customize(cu, header, directory, alternate):
    d5.stress.customize(cu, header, directory, alternate)
    src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    code = '#include <map>\n'+src.read_text()
    for before, after in (
        ('    Levels member', '    #include "../transmission/donor.hpp"\n    Levels member'),
        ('        static_assert(kInitialPopulation', '        flow.open(base+".flow");\n'
         '        static_assert(kInitialPopulation'),
        ('            triggers+=hits[i];\n        }', '            triggers+=hits[i];\n        }\n'
         '        if (frozen) transmit(z,j,a,b,bits);'),
        ('            const auto& x=member[j];', '            checkpoint(z,label,j);\n'
         '            const auto& x=member[j];'),
        ('    w.parents.close();', '    w.flow.close(); assert(w.flow);\n    w.parents.close();')
    ):
        code = opening.replace(src, code, before, after)
    src.write_text(code)


def capture(exe, base, row, reference):
    seed = int(row['seed'])
    job = subprocess.run([exe, str(seed), base], capture_output=True, text=True, timeout=360)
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


def run(work, mode, rows, reference):
    dest = work/mode
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        exe = opening.build(Path(tmp), mode, a.HERE/'depth.cpp', customize=customize)
        stamp = a.source(exe)
        (dest/'sources').write_text(stamp+'\n')
        for row in rows:
            seed = int(row['seed'])
            with tempfile.TemporaryDirectory(dir=work) as scratch:
                raw, roster = capture(exe, Path(scratch)/'archive', row, reference[seed])
            (dest/f'{seed}.flow').write_bytes(raw)
            (dest/f'{seed}.cohorts').write_bytes(roster)
            print(mode, seed, 'parentage, cohorts, frames and donations matched', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--mode', choices=d5.MODES)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    check(work.is_dir() and not work.is_relative_to(d5.REPO), 'external work directory required')
    rows = d5.assignments()
    data = json.loads(d5.RESULT.read_bytes())
    check(data['panel_sha256'] == sha256(d5.PANEL.read_bytes()).hexdigest(), 'panel hash')
    reference = {row['seed']: row for row in data['rows']}
    if args.smoke:
        rows = rows[:2]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, work, m, rows, reference) for m in d5.MODES if args.mode in (None, m)]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
