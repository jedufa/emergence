"""Compare lifetime and prefix replays in both recurrence builds.

Run python3 -BS stress.py here. The archived seed 3957669562 is a
fixture, outside the 256 prospective assignments. Both modes use
9,600 developmental ticks and five short 128-tick continuations
with and without self-connection expression. Build modes run in series.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.recurrence import driver


def customize(cu,level,directory,alternate):
    driver.customize(cu,level,directory,alternate)
    src=directory.parent/'duplication/recurrence/experiment.cpp'
    src.write_text(driver.old.opening.replace(src,src.read_text(),
        'int main(int argc,char** argv)', 'int recurrence_main(int argc,char** argv)'))


def run(mode):
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        exe=driver.old.opening.build(root,mode,HERE/'stress.cpp',customize=customize)
        text=subprocess.check_output([exe,root/'fixture'],text=True)
        digest=sha256((root/'fixture-off').read_bytes()).hexdigest()
        if digest!='d6ea417c789494bac18e1841df4422f284e880192a676755943460fe6072aa19':
            raise ValueError('archived CPU prefix drift')
    stats=dict((k,int(v)) for k,v in (line.split() for line in text.splitlines()))
    if (stats['synthetic_births']!=2*2*15*49 or stats['synthetic_networks']!=2*49*2 or
            stats['synthetic_replays']!=2*49*2*144*5 or
            stats['same_recent_history_examples']!=3 or
            stats['live_lag7_action_changes']<1 or stats['nonzero_diagonal_copies']<1 or
            stats['live_lag7_no_loop_controls']<1 or stats['challenge_winners']<1 or
            stats['native_vote_checks']<1 or stats['reused_slots_with_prior_history']<1):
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
