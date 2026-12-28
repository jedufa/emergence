"""Check the relative-expression operator against a dense CPU implementation.

Run python3 -BS stress.py in this directory. The two build variants run
sequentially and use disposable source copies. No population is evolved.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.relative import run as pilot


def customize(cu,level,directory,alternate):
    pilot.customize(cu,level,directory,alternate)
    src=directory.parent/'duplication/relative/experiment.cpp'
    src.write_text(pilot.old.opening.replace(src,src.read_text(),
        'int main(int argc,char** argv)', 'int pilot_main(int argc,char** argv)'))


def run(mode):
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        exe=pilot.old.opening.build(root,mode,HERE/'stress.cpp',customize=customize)
        text=subprocess.check_output([exe,root/'fixture'],text=True)
    stats=dict((k,int(v)) for k,v in (line.split() for line in text.splitlines()))
    if (stats['width_pairs']!=49 or stats['two_row_signed_cases']!=13**2*9 or
        stats['dense_cases']!=49*48*2*2+1 or stats['dense_updates']!=stats['dense_cases']*26 or
        stats['synthetic_births']!=4096 or stats['frozen_births']!=1024 or
        min(stats.values())<=0):
        raise ValueError(f'coverage failure: {mode}')
    return stats


if __name__=='__main__':
    a,b=run('main'),run('alt')
    if a!=b:
        raise ValueError('CPU build mismatch')
    body=json.dumps(a,indent=2,sort_keys=True)+'\n'
    if sys.argv[1:]==['--record']:
        with (HERE/'stress.json').open('x') as out:
            out.write(body)
    elif sys.argv[1:]:
        raise SystemExit('usage: stress.py [--record]')
    if body!=(HERE/'stress.json').read_text():
        raise ValueError('changed stress coverage')
    print(body,end='')
