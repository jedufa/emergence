"""Opt-in CPU integration test. Reproduce the recorded decision without a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

from prospect.build import ROOT
from .contract import dumps

# Reviewed study-level checksums, independent of temporary paths, leases and timestamps.
EXPECTED = ['77dd659b55f34fa7f6dec1eb6f68203e4c5bb1669d6782236f2a38791a1fd8af',
            '7ad280406a518b74eb4244439bb076213df2e045db015477caadec20425eee05']


def recorded(req):
    if req['target'] != [1, 1, -2, 1, -1, 1, 0]:
        raise ValueError('unexpected question')
    return dict(version=1, request_id=req['request_id'], attempt_id=req['attempt_id'],
                snapshot_sha256=req['snapshot_sha256'], evidence=[req['target_handle']],
                action='propose', hypothesis='Removal prevents survival on both informative fields.',
                alternative='The effect depends on the field.',
                prediction='Removal loses survival on both eligible fields.',
                falsifier='An informative matched field retains survival after removal.',
                analysis='matched_removal.v1',
                experiments=[dict(id='a', template='mechanism.v1', source=req['survey'], fields='unused')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    opt = parser.parse_args()
    root = opt.out.resolve()
    if root.is_relative_to(ROOT.parents[3]):
        parser.error('Choose an unused path outside the checkout')
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    cmd = [sys.executable, '-BS', '-m', 'consult']
    run = [*cmd, 'run', str(root)]
    subprocess.run([*run, '--first', '512', '--n', '1', '--index', '1'], check=True, cwd=ROOT)
    with tempfile.TemporaryDirectory() as work:
        inbox = Path(work).resolve()
        profile = inbox / 'test.json'
        profile.write_text(dumps(dict(provider='bridge', allow_external=True, directory=str(inbox))))
        env = dict(os.environ, XDG_STATE_HOME=work)
        with subprocess.Popen([*run, '--profile', str(profile), '--timeout', '30'],
                              cwd=ROOT, env=env) as supervisor:
            try:
                until = time.monotonic() + 30
                while not list(inbox.glob('*.request.json')):
                    if supervisor.poll() is not None or time.monotonic() > until:
                        raise RuntimeError('no request')
                    time.sleep(.05)
                req = json.loads(next(inbox.glob('*.request.json')).read_bytes())
                tmp = inbox / 'staged'
                tmp.write_text(dumps(recorded(req)))
                tmp.replace(inbox / (req['attempt_id']+'.response.json'))
                until = time.monotonic() + 600
                while not list((root/'runs').glob('q*/records/*.z')):
                    if supervisor.poll() is not None or time.monotonic() > until:
                        raise RuntimeError('no measurements')
                    time.sleep(.05)
                (root/'CANCEL').touch()
                if supervisor.wait(30) != 2:
                    raise RuntimeError('did not interrupt follow-up')
            finally:
                if supervisor.poll() is None:
                    supervisor.terminate()
    (root/'CANCEL').unlink()
    subprocess.run(run, check=True, cwd=ROOT)
    subprocess.run([*cmd, 'audit', str(root)], check=True, cwd=ROOT)
    db = sqlite3.connect(root / 'manager.sqlite')
    try:
        actual = [hashlib.sha256((root/'runs'/row[0]/'report.json').read_bytes()).hexdigest()
                  for row in db.execute('SELECT id FROM runs WHERE source IS NOT NULL ORDER BY rowid')]
        if actual != EXPECTED or db.execute('SELECT count(*) FROM attempts').fetchone()[0] != 1:
            raise RuntimeError('repeat differed or the adviser was called again')
        if list(db.execute('SELECT verdict FROM claims')) != [('contradicted',)]:
            raise RuntimeError('unexpected evaluation')
        print('Recorded proposal, interrupted execution and offline recovery verified.')
    finally:
        db.close()


if __name__ == '__main__':
    main()
