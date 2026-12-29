"""Add only a membership observer to the pinned, unchanged historical CPU replay."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from ... import native as assembly
from ....witness.native import private_work, validate_work
from ......inheritance.native import SEED, SOURCE

n, check = assembly.n, assembly.check
HERE = Path(__file__).resolve().parent
START, STOP = 57600, 72000


def digest(raw):
    return sha256(raw).hexdigest()


def verified_births(work):
    """Use only the already verified birth clock. No histories enter a new world."""
    prior = json.loads((assembly.HERE/'summary.json').read_bytes())
    for name in n.d5.MODES:
        path = work/(name+'.forms')
        check(not path.is_symlink() and digest(path.read_bytes()) == prior['sha256']
              and (work/(name+'.source')).read_text().strip() == prior['sources'][name],
              'archived birth record changed')
    with path.open() as stream:
        return {int(u): int(t) for u, t, _ in (line.split(None, 2) for line in stream)
                if int(t) > START}


def capture(folder, mode, row, reference, archive, sources, births):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        base = Path(tmp)/'archive'

        def patch(cu, header, directory, alternate):
            n.customize(cu, header, directory, alternate)
            check(n.a.source(Path(tmp)/mode) == sources[mode], 'historical source drift')
            src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
            code = src.read_text()
            for before, after in (
                ('    Levels member', (HERE/'observe.hpp').read_text() + '\n    Levels member'),
                ('        flow.open(base+".flow");',
                 '        flow.open(base+".flow"); exits.open(base+".exits"); assert(exits);'),
                ('        Loop::after(z,tick);', '        Loop::after(z,tick); observe_window(z,tick);'),
                ('    w.flow.close();', '    w.exits.close(); assert(w.exits);\n    w.flow.close();')
            ):
                code = n.opening.replace(src, code, before, after)
            src.write_text(code)

        exe = n.opening.build(Path(tmp), mode, n.a.HERE/'depth.cpp', customize=patch)
        flow, _ = n.capture(exe, base, row, reference)
        check(digest(flow) == archive['native_sha256'], 'historical donations')
        parents = n.PARENTS.iter_unpack(base.with_suffix('.parents').read_bytes())
        observed = {u: t for t, slot, u, a, b in parents if t > START}
        check(observed == births and len(births) == len(archive['donors']), 'birth clock')
        return n.a.source(exe), base.with_suffix('.exits').read_bytes()


def observe(work, folder):
    work, folder = validate_work(work), private_work(folder, empty=True)
    check(not folder.is_relative_to(work), 'separate observation directory required')
    births = verified_births(work)
    prior = json.loads(n.d5.RESULT.read_bytes())
    check(digest(n.d5.PANEL.read_bytes()) == prior['panel_sha256'], 'historical panel')
    row = next(r for r in n.d5.assignments() if int(r['seed']) == SEED)
    reference = next(r for r in prior['rows'] if r['seed'] == SEED)
    archive = json.loads(SOURCE.read_bytes())
    pins = json.loads((n.HERE/'data/results.json').read_bytes())['sources']
    first, stamps = None, {}
    for mode in n.d5.MODES:
        stamps[mode], raw = capture(folder, mode, row, reference, archive, pins, births)
        check(len(raw.splitlines()) == STOP-START+1, 'boundary coverage')
        if first is None:
            first = raw
        check(first == raw, 'membership drift between builds')
        print(mode, 'verified historical frames, parents, birth clock and donations', flush=True)
    check(len(set(stamps.values())) == 2, 'distinct observer builds')
    receipt = dict(sources=stamps, exits_sha256=digest(first), transmission_sha256=digest(SOURCE.read_bytes()))
    for name, data in (('exits.txt', first), ('native.json', json.dumps(receipt, sort_keys=True).encode())):
        with (folder/name).open('xb') as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(data)
    print('Both builds agreed at every boundary.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='existing private witness and assembly records')
    cli.add_argument('--observations', type=Path, required=True, help='fresh private external directory')
    args = cli.parse_args()
    observe(args.work, args.observations)
