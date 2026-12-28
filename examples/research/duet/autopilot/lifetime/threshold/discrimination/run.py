"""Recompute the archived study. Use --replay to compare every row from two native builds."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from . import model as m, query, report

HERE = Path(__file__).resolve().parent
PROTOCOL = 'duet.threshold.discrimination.v1'
BUILDS = m.t.f.census.BUILDS


def build(work, mode):
    source = HERE/'replay.cpp'
    exe = m.e.opening.build(work, mode, source, customize=m.native.customize)
    extras = ('PLAN.md', 'CROSSOVER.md', 'PHASE.md', 'EXCHANGE.md', 'model.py',
              'query.py', 'scoring.py', 'exchange.py', 'report.py', 'run.py')
    files = m.t.f.census.stamp(exe, mode, source, (
        '../threshold/fixture.py', '../threshold/transplant.py',
        '../threshold/feasibility/native.py', '../threshold/feasibility/scan.py',
        '../ecology/run.py', '../living/native.py', 'census.py',
        *('../threshold/discrimination/'+name for name in extras)))
    return exe, m.e.digest(files)


def capture(work, mode, inputs, policy, genes):
    exe, stamp = build(work, mode)
    calibration = [128, *m.forced(m.GATHER), 2, *([0]*22), 0, 0, 0, 0]
    samples = m.native.observe(exe, calibration)
    tape = m.physical(samples)
    choices = query.design(tape, policy)
    args = [*inputs, 1, *(f['stock'] for f in tape),
            *(choices[n]['cross'] for n in sorted(choices))]
    with tempfile.TemporaryFile(dir=work) as out:
        subprocess.run([exe, work/'observer'], input=' '.join(map(str, args)).encode(), stdout=out,
                       timeout=600, check=True)
        out.seek(0)
        result = report.analyze(tape, policy, genes, out)
    return stamp, samples, result


def verify(folder=HERE, *, record=False, replay=False):
    inputs, policy, genes = m.donor()
    if replay or record:
        stamps, samples = {}, None
        for mode in BUILDS:
            with tempfile.TemporaryDirectory() as work:
                stamps[mode], rows, checked = capture(Path(work), mode, inputs, policy, genes)
            if samples is None:
                samples, data = rows, checked
            else:
                m.check(samples == rows and checked == data, 'build disagreement')
        calibration = dict(samples=samples, sources=stamps)
    else:
        calibration = json.loads((folder/'calibration.json').read_bytes())
        stamps = calibration['sources']
        data = report.analyze(m.physical(calibration['samples']), policy, genes)
    m.check(set(stamps) == set(BUILDS) and len(set(stamps.values())) == 2, 'missing source stamp')
    results, files = data
    files['calibration.json'] = m.e.emit(calibration)
    results.update(protocol=PROTOCOL, donor=m.e.digest(m.e.emit(inputs)),
                   sha256={k: m.e.digest(v) for k, v in files.items()})
    files['results.json'] = (json.dumps(results, sort_keys=True, indent=2)+'\n').encode()
    for name, blob in files.items():
        path = folder/name
        if record:
            m.e.late.save(path, blob)
        m.check(path.read_bytes() == blob, 'changed receipt '+name)
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=HERE)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--record', action='store_true')
    group.add_argument('--replay', action='store_true')
    result = verify(**vars(cli.parse_args()))
    print(PROTOCOL, result['decisions'], result['exchange']['totals'])
