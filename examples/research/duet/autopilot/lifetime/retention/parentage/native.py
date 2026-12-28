"""Reproduce the stale-reading experiment only on factual archive paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ..consequence import native as base

n, check = base.n, base.check


def patch(cu, header, directory, alternate):
    base.patch(cu, header, directory, alternate)
    edit = n.opening.replace
    src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    code = edit(src, src.read_text(), '    Levels member',
                '    #include "../retention/parentage/stale.hpp"\n    Levels member')
    src.write_text(edit(src,code,'    w.finish();','    w.stale_finish();'))
    field = directory.parent/'growth/field.hpp'
    code=edit(field,field.read_text(),
              'requires { observer.forks(z,score,poison,env.minimum); }',
              'requires { observer.stale(z,score,poison,env.minimum); }')
    field.write_text(edit(field,code,
                          '            observer.forks(z,score,poison,env.minimum);',
                          '            observer.stale(z,score,poison,env.minimum);'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--section',choices=['focus','other','all'],default='all')
    cli.add_argument('--mode',choices=n.d5.MODES)
    args = cli.parse_args()
    work = args.work.resolve()
    check(work.is_dir() and not work.is_relative_to(n.d5.REPO), 'external workspace required')
    rows = [r for r in n.d5.assignments() if args.section=='all' or
            (args.section=='focus')==(int(r['seed'])==base.old.SEED)]
    check(len(rows)==dict(focus=1,other=16,all=17)[args.section], 'wrong roster')
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(base.run,work,m,rows,patch) for m in n.d5.MODES if args.mode in (None,m)]
        for job in jobs:
            job.result()
    if not args.mode:
        for row in rows:
            name = row['seed']+'.forks'
            check((work/'main'/name).read_bytes()==(work/'alt'/name).read_bytes(), 'build drift')


if __name__=='__main__':
    main()
