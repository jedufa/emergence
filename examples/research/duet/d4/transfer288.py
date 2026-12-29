"""Reproduce the pressure histories with only the challenge threshold changed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import audit, build, gradient as g, pressure as p, run as r
from .run import require

LEVEL = 288
BLOCKS = ('b05', 'b06', 'b07', 'b08')
DESIGN = r.HERE/'transfer288.md'
NATIVE = r.HERE/'pressure.cpp'


def substitute(text):
    call = 'play(*z,env,challenge,384,false,probe,*w)'
    return build.opening.replace(NATIVE, text, call, call.replace('384', str(LEVEL)))


def customize(cu, level, directory, alternate):
    build.customize(cu, level, directory, alternate)
    path = directory.parent.parent/'d4/pressure.cpp'
    path.write_text(substitute(path.read_text()))


def compile_copy(work):
    # As in build.py, compile relative paths in a separate process.
    command = """import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from examples.research.duet.d4 import transfer288 as t
t.build.opening.build(Path('.'), 'main', t.NATIVE, customize=t.customize)
"""
    subprocess.run([sys.executable, '-IBS', '-c', command, r.REPO], cwd=work, check=True)
    tree = work/'main-source'
    path = NATIVE.relative_to(r.REPO)
    require((tree/path).read_text() == substitute(NATIVE.read_text()), 'native substitution')
    deps = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', path],
                                   cwd=tree, text=True)
    paths = {(tree/n).resolve().relative_to(tree) for n in deps.replace('\\\n', ' ').split()[1:]}
    manifest = ''.join(f'{r.digest(tree/n)}  {n}\n' for n in sorted(paths))
    (work/'main.sources').write_text(manifest)
    return work/'main'


def one(exe, work, parent):
    folder = work/parent['seed']
    frames = folder/'frames'
    frames.mkdir(parents=True)
    perm = p.schedule(parent['field'])[2][:22]
    with (folder/'output').open('xb') as out, (folder/'errors').open('xb') as err:
        subprocess.run([exe, frames, parent['seed'], parent['field'], perm],
                       stdout=out, stderr=err, timeout=2400, check=True)
    rows = p.extract(frames, parent, (folder/'output').read_bytes())
    start, fixed = rows[0][0], rows[1][0]
    start['bad_288'] = g.hazard_counts(parent['field'])[LEVEL]
    require(start['prefix'] == parent['prefix_sha256'] and
            (fixed['sha256'], fixed['prior']) == (parent['entry_sha256'], parent['entry_prior_sha256'])
            and all(fixed[k]+int(parent['challenge_'+k]) == int(parent[k]) for k in ('ticks', 'births')),
            'fixed development replay')
    r.emit(folder/'extracted.json', rows)
    shutil.rmtree(frames)
    return rows


def run(source, work, jobs):
    require(not work.is_relative_to(r.REPO) and 1 <= jobs <= 5, 'external CPU work directory and 1–5 jobs')
    parents, starts = g.parents(source, 'check')
    require(tuple(parents) == BLOCKS, 'panel')
    work.mkdir(parents=True)
    receipt = dict(parent=parents, jobs=jobs, level=LEVEL, design=r.digest(DESIGN),
                   native=r.digest(NATIVE), driver=r.digest(Path(__file__)),
                   pressure=r.digest(Path(p.__file__)), builder=r.digest(Path(build.__file__)))
    begin = time.monotonic()
    exe = compile_copy(work)
    t0 = time.monotonic()
    receipt.update(binary=r.digest(exe), sources=r.digest(work/'main.sources'), build_seconds=t0-begin,
                   patched=r.digest(work/'main-source'/NATIVE.relative_to(r.REPO)))
    r.emit(work/'launch.json', receipt)
    tables = [[] for _ in p.FILES]
    with ThreadPoolExecutor(jobs) as pool:
        for i, groups in enumerate(pool.map(lambda x: one(exe, work, x), starts), 1):
            for table, rows in zip(tables, groups, strict=True):
                table.extend(rows)
            if i % 8 == 0:
                print(i, '/', len(starts), round(time.monotonic()-t0, 1), flush=True)
    for name, rows in zip(p.FILES, tables, strict=True):
        r.table(work/name, rows)
    r.emit(work/'receipt.json', dict(**receipt, elapsed=time.monotonic()-t0,
                                     **{k: r.digest(work/k) for k in p.FILES}))


def validate(parent, tables, copies):
    """Derive a fixed reference from the independently measured challenge components."""
    for (level, mode), ref in zip([(v, m) for v in (LEVEL, 384) for m in g.MODES], copies, strict=True):
        g.validate(parent, ref, level, mode)
    expected = dict(parent)
    intact, latest, original, _ = copies
    require(int(tables[0][0]['bad_288']) == int(intact['hazards']), 'challenge pressure count')
    # Total at 288 = archived total minus original 384 challenge plus new 288 challenge.
    for k in p.TOTALS:
        expected[k] = int(parent[k])-int(original[k])+int(intact[k])
        if 'challenge_'+k in parent:
            expected['challenge_'+k] = intact[k]
    entered = int(parent['entry_active'])
    if entered:
        expected.update(active=intact['active'], normal_sha256=intact['sha256'],
                        normal_prior_sha256=intact['prior'])
    start, branches, trials = p.validate(expected, tables)
    for ref in (intact, latest):
        trial = trials['fixed', 8, ref['mode']]
        require(all(trial[k] == int(ref[k]) for k in [*p.TOTALS, 'retained', 'active', 'altered'])
                and (not entered or (trial['sha256'], trial['prior']) == (ref['sha256'], ref['prior'])),
                'independent fixed 288 challenge')
    return start, branches, trials


def check(source, work, gradient):
    prior = g.check(source, gradient/'calibration', 'calibration')
    require(prior['selected'] == LEVEL and prior['levels']['288']['intact']['alive'] == 40
            and prior['entrants'] == 85, 'calibration choice')
    g.check(source, gradient/'check', 'check', prior)
    parents, starts = g.parents(source, 'check')
    receipt = r.assist.load(work/'receipt.json')
    require(tuple(parents) == BLOCKS and receipt['parent'] == parents and receipt['level'] == LEVEL
            and receipt['design'] == r.digest(DESIGN) and receipt['native'] == r.digest(NATIVE)
            and receipt['patched'] == r.sha256(substitute(NATIVE.read_text()).encode()).hexdigest()
            and all(receipt[name] == r.digest(work/name) for name in p.FILES), 'transfer receipt')
    tables = [audit.rows(work/name) for name in p.FILES]
    grid = gradient/'check/copies.csv'
    copies = audit.rows(grid)
    require([len(t) for t in tables] == [512, 1536, 6144] and len(copies) == 2048, 'panel coverage')
    rows = [validate(x, [t[i*n:(i+1)*n] for t, n in zip(tables, (1, 3, 12), strict=True)],
                     copies[4*i:4*i+4]) for i, x in enumerate(starts)]
    return summarize(rows, r.digest(grid))


def summarize(rows, check_sha256):
    result = p.summarize(rows)

    def joint(h):
        return {int(s['seed']): int(all(q[h, rate, 'intact']['active'] for rate in (8, 16)))
                for s, _, q in rows}

    result['primary'] = r.assist.contrast(joint('permuted'), joint('ordered'), 1, False)
    result['gradient_check_sha256'] = check_sha256
    result['entered_all_histories'] = sum(all(y['active'] for y in d.values()) for _, d, _ in rows)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, help='restored expansion ledgers')
    cli.add_argument('work', type=Path)
    cli.add_argument('--jobs', choices=range(1, 6), type=int, default=1)
    cli.add_argument('--audit', type=Path, metavar='GRADIENT', help='read-only check against both panels')
    args = cli.parse_args()
    paths = args.source.resolve(), args.work.resolve()
    if args.audit:
        print(json.dumps(check(*paths, args.audit.resolve()), indent=2, sort_keys=True))
    else:
        run(*paths, args.jobs)
