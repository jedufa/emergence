"""Compile the CPU model and syntax-check every D4 experiment against the same copied headers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import run as r


def check(work, jobs):
    r.require(not work.is_relative_to(r.REPO),'external directory required')
    work.mkdir(parents=True)
    with TemporaryDirectory(dir=work) as name:
        base=Path(name)
        exe=r.build(base)
        tree=base/'main-source'
        sources=sorted(p.relative_to(r.REPO) for p in r.HERE.glob('*.cpp'))
        r.require(sources and all(r.digest(tree/p)==r.digest(r.REPO/p) for p in sources),
                  'missing or stale copied D4 source')

        def compile_one(source):
            subprocess.run(['g++','-std=c++20','-fno-strict-aliasing','-DDUET_UNITS=2',
                            '-fsyntax-only',source],cwd=tree,check=True)
            return source.name,r.digest(tree/source)

        with ThreadPoolExecutor(jobs) as pool:
            result=dict(compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
                        native=r.digest(exe),dependencies=r.digest(exe.with_suffix('.sources')),
                        checked=dict(pool.map(compile_one,sources)))
    r.emit(work/'receipt.json',result)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--jobs',type=int,choices=range(1,5),default=1)
    args=parser.parse_args()
    result=check(args.work.resolve(),args.jobs)
    print(json.dumps(dict(compiler=result['compiler'],sources=len(result['checked']))))
