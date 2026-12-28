"""Check the sensory study in both disposable CPU builds, sequentially.

Run python3 -BS stress.py here. The selected archived seed is used only
as an integration fixture for 4,800 development ticks and four 48-tick
continuations per input law. These checks are outside the paired panel.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.feedback import driver


def customize(cu,level,directory,alternate):
    driver.customize(cu,level,directory,alternate)
    src=directory.parent/'duplication/feedback/experiment.cpp'
    src.write_text(driver.old.opening.replace(src,src.read_text(),
        'int main(int argc,char** argv)', 'int sensor_main(int argc,char** argv)'))


def run(mode):
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        exe=driver.old.opening.build(root,mode,HERE/'stress.cpp',customize=customize)
        text=subprocess.check_output([exe,root/'fixture'],text=True)
    stats=dict((k,int(v)) for k,v in (line.split() for line in text.splitlines()))
    if (stats['synthetic_observation_cases']!=5*513*3 or
            stats['synthetic_networks']!=5*49*2 or
            stats['synthetic_replays']!=5*49*2*144*4 or
            stats['live_input_laws']!=5 or min(stats.values())<=0):
        raise ValueError(f'coverage failure in {mode}: {stats}')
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
