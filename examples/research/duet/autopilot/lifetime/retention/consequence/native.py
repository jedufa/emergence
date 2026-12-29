"""Instrument only disposable historical builds. Never advance an altered world twice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from ...inheritance import native as old

n, check = old.n, old.check
HERE = Path(__file__).resolve().parent


def patch(cu, header, directory, alternate):
    old.patch(cu, header, directory, alternate)
    src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    edit = n.opening.replace
    code = src.read_text()
    for before, after in (
        ('#include "../inheritance/choices.hpp"', '#include "../retention/consequence/observe.hpp"'),
        ('        prepare(base);', '        logbook.open(base+".forks");'),
        ('        before_choice(z);', ''),
        ('        after_choice(z);', ''),
        ('            if (tick==57600 && !last) initial.push_back(z.net[j]);', ''),
        ('        Loop::birth(z,j,e,key);', '        Loop::birth(z,j,e,key); newborn(j,e.agent_id);'),
        ('    w.finish(z,base);', '    w.finish();'),
    ):
        code = edit(src, code, before, after)
    src.write_text(code)
    field = directory.parent/'growth/field.hpp'
    anchor = '        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),'
    code = edit(field, field.read_text(), anchor, '''
        if constexpr (requires { observer.forks(z,score,poison,env.minimum); })
            observer.forks(z,score,poison,env.minimum);
''' + anchor)
    # Apply the unaltered settlement body to a view of the copied
    # physical world with a shared, read-only parent lookup.
    level = directory.parent/'level/study.hpp'
    level.write_text(edit(level, level.read_text(), 'inline void split_fee(State& z,',
                          'template<class Account> inline void split_fee(Account& z,'))
    anchor = '        levels::split_fee(z,actions);'
    field.write_text(edit(field, code, anchor, anchor + """
        if constexpr (requires { observer.confirm(z); }) observer.confirm(z);
"""))


def run(work, mode, rows, customize=patch):
    dest = work/mode
    dest.mkdir(exist_ok=True)
    ref = json.loads(n.d5.RESULT.read_bytes())
    check(ref['panel_sha256'] == sha256(n.d5.PANEL.read_bytes()).hexdigest(), 'panel hash')
    reference = {r['seed']:r for r in ref['rows']}
    with tempfile.TemporaryDirectory(dir=work) as build:
        exe = n.opening.build(Path(build), mode, n.a.HERE/'depth.cpp', customize=customize)
        (dest/'sources').write_text(n.a.source(exe)+'\n')
        for row in rows:
            seed = int(row['seed'])
            data = json.loads((n.HERE/'data'/f'{seed}.json').read_bytes())
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                base = Path(tmp)/'archive'
                raw, _ = n.capture(exe, base, row, reference[seed])
                check(sha256(raw).hexdigest()==data['native_sha256'], 'transmission drift')
                (dest/f'{seed}.forks').write_bytes(base.with_suffix('.forks').read_bytes())
            print(mode, seed, 'frames, parentage and transmissions matched',flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--focus', action='store_true')
    cli.add_argument('--mode', choices=n.d5.MODES)
    args = cli.parse_args()
    work = args.work.resolve()
    check(work.is_dir() and not work.is_relative_to(n.d5.REPO), 'external workspace required')
    rows = [r for r in n.d5.assignments() if not args.focus or int(r['seed'])==old.SEED]
    check(len(rows)==(1 if args.focus else 17), 'wrong historical roster')
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, work, m, rows) for m in n.d5.MODES if args.mode in (None,m)]
        for job in jobs:
            job.result()
    if not args.mode:
        for row in rows:
            name = row['seed']+'.forks'
            check((work/'main'/name).read_bytes()==(work/'alt'/name).read_bytes(), 'build drift')


if __name__ == '__main__':
    main()
