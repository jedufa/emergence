"""Interrupt live workers twice and compare every counter and frame on recovery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import signal
import subprocess

from . import audit, run as r


def rejects(function, label):
    try:
        function()
    except ValueError as exc:
        r.require(label in str(exc), 'wrong rejection '+str(exc))
        return
    raise AssertionError('unsafe recovery '+label)


def exercise(root, exe):
    case, = (x for x in audit.rows(r.HERE/'data/discovery/structure/structure.csv')
             if x['seed']=='1141044428' and x['layout']=='rotating_scattered')
    args = (int(case['seed']), 'combined', int(case['field']))
    live = r.simulate(exe, root/'intact', *args, geometry=3)
    for k in case.keys() & live.keys():
        r.require(str(live[k]) == case[k], 'historical geometry '+k)
    previous = root/'empty'
    previous.mkdir()
    history = []
    for join in (1, 3):
        path = root/f'killed{join}'
        def kill(s, process):
            history.append(s)
            if s==join:
                process.kill()
        try:
            r.recover(exe, previous, path, *args, geometry=3, on_join=kill)
            raise AssertionError('missed interrupt')
        except subprocess.CalledProcessError as e:
            r.require(e.returncode == -signal.SIGKILL, 'unexpected failure')
        r.require((path/f'state{join}.sealed').is_file() and not (path/'output').exists(),
                  'interrupted stage')
        previous = path
    r.require(history == [1,1,3], 'missing join or replay from birth')
    for layout, rate in ((0,8),(3,9),(2,8)):
        rejects(lambda: r.recover(exe, previous, root/f'mismatch{layout}', *args,
                                   geometry=layout, rate=rate), 'checkpoint ecology')
    recovered = r.recover(exe, previous, root/'recovered', *args, geometry=3,
                          on_join=lambda s, _: history.append(s))
    r.require(history == [1,1,3,3] and recovered == live, 'whole-world recovery')
    for name in ['output','state1.sealed','state3.sealed',*r.STATES]:
        r.require(r.digest(root/'intact'/name)==r.digest(root/'recovered'/name), 'bytes '+name)
    # Tamper only with a disposable copy of a completed prefix.
    path = root/'bad'
    path.mkdir()
    (path/'prefix').write_bytes(b'wrong')
    (path/'state1.sealed').write_bytes((previous/'state1.sealed').read_bytes())
    rejects(lambda: r.recover(exe, path, root/'denied', *args, geometry=3), 'checkpoint history')
    # Non-default geometry, recovery and an independent seasonal clock.
    pilot = (1130130379, 'combined', 1315040715, 8192)
    mix = r.simulate(exe, root/'mixed', *pilot, geometry=2, rate=57600)
    r.require(mix['entry_active'], 'missing seasonal join')
    for s in (1,3):
        r.simulate(exe, root/f'mixed{s}', *pilot, geometry=2, rate=57600,
                   parent=root/'mixed', stage=s)
    return dict(control=live, mixed=mix, joins=history)


def run(work, existing=None):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    work.mkdir(parents=True)
    def one(mode):
        root = work/mode
        exe = existing/mode/mode if existing else r.build(root, mode)
        return exercise(root, exe), dict(binary=r.digest(exe),sources=r.digest(exe.with_suffix('.sources')))
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(one, ('main','alt'))
    r.require(a[0]==b[0], 'independent builds')
    r.emit(work/'recovery.json', dict(**a[0],main=a[1],alt=b[1],
           driver=r.digest(Path(__file__)), runtime=r.digest(r.HERE/'run.py')))
    print('Two builds matched. Four SIGKILLs recovered. Wrong schedules and changed history rejected.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    opt = cli.parse_args()
    run(opt.work.resolve())
