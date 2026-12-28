"""Isolated decision replay, trained on real surviving harvests on both sides."""
from pathlib import Path
import subprocess

from .. import transplant as t

check, e, HERE = t.check, t.e, Path(__file__).resolve().parent


def customize(cu, header, directory, alternate):
    t.customize(cu, header, directory, alternate)
    source = directory.parent.parent/'autopilot/lifetime/threshold/transplant.cpp'
    text = source.read_text()
    marker = 'int main(int argc,char** argv)'
    check(text.count(marker) == 1, 'fixture source drift')
    source.write_text(text.split(marker)[0])


def build(work, mode):
    source = HERE/'replay.cpp'
    exe = e.opening.build(work, mode, source, customize=customize)
    files = t.f.census.stamp(exe, mode, source, (
        '../threshold/fixture.py', '../threshold/transplant.py', '../threshold/feasibility/native.py',
        '../threshold/feasibility/scan.py', '../threshold/feasibility/replay.py',
        '../threshold/feasibility/common.py', '../threshold/feasibility/REPEATED.md',
        '../threshold/feasibility/COMMON.md', '../threshold/feasibility/PLAN.md',
        '../ecology/run.py', '../living/native.py', 'census.py'))
    return exe, e.digest(files)


def observe(exe, inputs):
    raw = subprocess.check_output([exe, exe.parent/'observer'], input=' '.join(map(str, inputs)),
                                  text=True, timeout=120)
    out = []
    for line in raw.splitlines():
        tag, *nums = line.split()
        check(tag == 'step', 'invalid native output')
        out.append(list(map(int, nums)))
    return out


def calibration(exe):
    """Check all allowed widths. Upkeep may depend on width."""
    policy = [0]*112
    policy[80] = 1
    outputs = []
    for width, n in enumerate(t.f.census.p.OFFSETS):
        outputs.append(observe(exe, [128, *policy, width, *([0]*n), 0, *([0]*width), 0]))
    return outputs


def tape(outputs):
    policy = [0]*112
    policy[80] = 1
    reference = []
    check(len(outputs) == 7, 'calibration coverage')
    for width, rows in enumerate(outputs):
        check(len(rows) == 9, 'tape duration')
        energy, health, h = 128, 96, [0]*width
        for tick, row in enumerate(rows):
            d = t.step(row, {'policy': policy}, [0]*90, tick, 0, 0, energy, health, h, 0, 1)
            check(d['action'] == 5 and d['alive'] and d['fee'] == 0 and
                  d['stock'] <= 159 and -127 < d['features'][15] < 127, 'reference assumptions')
            energy, health = d['after'], d['remaining']
            common = {k: v for k, v in d.items() if k not in ('hidden', 'updated')}
            if width:
                check(common == reference[tick], 'width-sensitive tape')
            else:
                reference.append(common)
    return reference
