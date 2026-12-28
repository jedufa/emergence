"""Reproduce the fixed CPU pedigree panel in both historical native builds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tempfile

from examples.research.duet.autopilot.lifetime.durable import run as d5
from examples.research.duet.experience.duplication.delay.run import save
from .pedigree import Graph, check, path_totals, samples, summarize

HERE = Path(__file__).resolve().parent
COUNTERS = (*d5.COUNTS, 'points', 'growths', 'eligible')


def source(exe):
    root = exe.parent/(exe.name+'-source')
    src = HERE.relative_to(d5.REPO)/'depth.cpp'
    names = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', src],
                                    cwd=root, text=True).replace('\\\n', ' ').split()[1:]
    paths = {(root/name).resolve().relative_to(root) for name in names}
    paths.update((HERE/name).resolve().relative_to(d5.REPO) for name in
                 ('run.py', 'pedigree.py', 'PLAN.md', '../durable/run.py'))
    manifest = ''.join(f'{sha256((root/p).read_bytes()).hexdigest()}  {p}\n' for p in sorted(paths))
    return sha256(manifest.encode()).hexdigest()


def encode(rows, header=True):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator='\n')
    if header:
        writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode('ascii')


def schedule(row):
    end = int(row['ticks'])+int(row['normal_ticks'])
    result = [('founders', 0), ('opening', 512)]
    if int(row['active']):
        result.append(('entry', 57600))
    if int(row['normal_active']):
        result.append(('endpoint', 72000))
    else:
        result.extend([('last', end-1), ('loss', end)])
    return result


def observe(exe, base, row, reference):
    seed = int(row['seed'])
    outcome = subprocess.run([exe, str(seed), base], capture_output=True, text=True, timeout=180)
    check(outcome.returncode == 0, f'{exe.name} {seed} {outcome.stderr}')
    check(list(map(int, outcome.stdout.split())) == [int(row[k]) for k in COUNTERS],
          f'{seed} archived counts')

    def read(name):
        return base.with_suffix('.'+name).read_bytes()

    for name in d5.FRAMES:
        check(sha256(read(name)).hexdigest() == row[name.replace('.', '_')+'_sha256'],
              f'{seed} archive drift at {name}')
    parents, edges, cohorts = read('parents'), read('edges'), read('cohorts')
    check(sha256(parents).hexdigest() == reference['parents_sha256'], f'{seed} parent transcript')
    roster = list(samples(cohorts.decode('ascii')))
    check([(s[0], s[1]) for s in roster] == schedule(row), f'{seed} missed observation')
    graph = Graph(parents, edges, [s[1] for s in roster])
    worlds, paths, members = [], [], []
    for snap in roster:
        world, people = graph.census(seed, snap)
        if world['cohort'] in ('entry', 'endpoint'):
            key = 'active' if world['cohort'] == 'entry' else 'normal_active'
            check(world['live'] == int(row[key]), f'{seed} archived census')
        worlds.append(world)
        paths.extend(path_totals(people))
        members.extend(people)
    print(exe.name, seed, 'depths and archive matched', flush=True)
    return worlds, paths, members, edges, cohorts


def run(mode, work, rows, reference):
    worlds, paths, example = [], [], []
    people = bytearray()
    inputs = {'edges': sha256(), 'cohorts': sha256()}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        exe = d5.stress.driver.old.opening.build(Path(tmp), mode, HERE/'depth.cpp',
                                                  customize=d5.stress.customize)
        fingerprint = source(exe)
        for row in rows:
            seed = int(row['seed'])
            with tempfile.TemporaryDirectory(dir=work) as scratch:
                w, p, m, edges, cohorts = observe(exe, Path(scratch)/'archive', row, reference[seed])
            worlds.extend(w)
            paths.extend(p)
            people.extend(encode(m, header=not people))
            inputs['edges'].update(edges)
            inputs['cohorts'].update(cohorts)
            if seed == 2936007318:
                # The census is sorted by UID, with both paths adjacent.
                example = [x for x in m if x['cohort'] == 'entry'][:2]
    receipts = {name: h.hexdigest() for name, h in inputs.items()}
    return fingerprint, (worlds, paths, people, receipts, example)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True, help='existing directory outside checkout')
    parser.add_argument('--members', type=Path, help='optional private per-path CSV outside checkout')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--record', action='store_true')
    mode.add_argument('--smoke', action='store_true', help='early loss and first entrant only')
    args = parser.parse_args()
    check(args.work.is_dir() and not args.work.resolve().is_relative_to(d5.REPO), 'work directory')
    if args.members:
        check(args.members.parent.is_dir() and not args.members.resolve().is_relative_to(d5.REPO)
              and not args.members.exists(), 'choose a new private member file')
    rows = d5.assignments()
    if args.smoke:
        rows = rows[:2]
    ref = json.loads(d5.RESULT.read_text())
    check(ref['panel_sha256'] == sha256(d5.PANEL.read_bytes()).hexdigest(), 'panel hash')
    reference = {r['seed']: r for r in ref['rows']}
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(run, m, args.work, rows, reference) for m in d5.MODES]
        (main_hash, data), (alt_hash, other) = [t.result() for t in tasks]
    check(main_hash != alt_hash and data == other, 'builds disagree or share one source')
    worlds, paths, people, receipts, example = data
    tables = {'worlds.csv': encode(worlds), 'paths.csv': encode(paths)}
    summary = dict(panel_sha256=ref['panel_sha256'], d5_sha256=sha256(d5.RESULT.read_bytes()).hexdigest(),
                   sources=dict(main=main_hash, alt=alt_hash), transcripts=receipts,
                   tables={name: sha256(value).hexdigest() for name, value in tables.items()},
                   members_sha256=sha256(people).hexdigest(), example=example, samples=summarize(worlds))
    tables['results.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    for name, content in tables.items():
        if args.record:
            save(HERE/name, content)
        elif not args.smoke:
            check((HERE/name).read_bytes() == content, 'report drift '+name)
    if args.members:
        with args.members.open('xb') as f:
            f.write(people)
    print(len(rows), 'historical worlds,', len(worlds), 'samples,', people.count(b'\n')-1, 'member paths')


if __name__ == '__main__':
    main()
