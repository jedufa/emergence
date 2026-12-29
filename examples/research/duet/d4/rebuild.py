"""Reproduce a native world and both sealed restarts across independent build paths."""
import argparse
from pathlib import Path
import subprocess

from . import run as r


def verify(work,first,second,alt):
    images=[r.digest(x) for x in (first,second,alt)]
    for exe in (first,second,alt):
        r.require(str(exe.parent).encode() not in exe.read_bytes(),'private build path present')
    r.require(first.parent!=second.parent and r.identity(first)==r.identity(second)
              and images[2]!=images[0],'binary reproducibility')
    seed=1130280209
    params=dict(seed=seed,arm='combined',field=1315190545,geometry=3,challenge_risk=0,
                development_risk=[144]*23+[0])
    source=work/'parent'
    rows=[r.simulate(first,source,**params)]
    for stage in (1,3):
        rows.append(r.simulate(second,work/f'from{stage}',parent=source,stage=stage,**params))
        try:
            r.restore(source,seed,stage,r.identity(alt))
        except ValueError:
            pass
        else:
            raise ValueError('accepted an incompatible build')
    rows.append(r.simulate(alt,work/'alternate',**params))
    r.require(all(x==rows[0] for x in rows) and rows[0]['ticks']==72000
              and rows[0]['active']>0,'trajectory mismatch')
    r.table(work/'results.csv',rows)
    r.emit(work/'receipt.json',dict(compiler=subprocess.check_output(
        ['g++','-dumpfullversion'],text=True).strip(),parameters=params,binaries=images,
        dependencies=[r.digest(x.with_suffix('.sources')) for x in (first,second,alt)],
        drivers=[r.digest(r.HERE/p) for p in ('build.py','run.py','rebuild.py')],
        rows=['original','rebuilt from stage 1','rebuilt from stage 3','alternate from founding'],
        results=r.digest(work/'results.csv')))


def main(work):
    r.require(not work.is_relative_to(r.REPO),'external directory required')
    work.mkdir(parents=True)
    verify(work,r.build(work/'a'),r.build(work/'longer path'),r.build(work/'c','alt'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    main(cli.parse_args().work.resolve())
