"""Use the unchanged activation observer on just the six known carriers."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile

from .. import run as window
from .....witness.native import UID, private_work, validate_work
from ......activation import cohort, decisions, native as observer

check, digest, r = cohort.check, cohort.digest, cohort.r
RECOVERY = '2a7819cf7ee6d84756915d400e6fe3cb1e60a0c0a40aa50a5ad02beb8950ead5'


def select():
    raw = (window.HERE/'recovery.json').read_bytes()
    check(digest(raw) == RECOVERY, 'carrier history changed')
    matches = json.loads(raw)['matches']
    selected = {row['child'] for row in matches}
    original = json.loads((cohort.HERE/'summary.json').read_bytes())
    raw = r.source.SOURCE.read_bytes()
    check(digest(raw) == original['archive'], 'controller archive changed')
    archive = json.loads(raw)
    pairs, donors = cohort.b.f.ancestry(archive)
    key = sorted(pairs[UID])
    actual = {u for u in pairs if u >= archive['first_child'] and sorted(pairs[u]) == key}
    check(selected == actual and len(matches) == len(selected) == 6, 'frozen matches')
    children = defaultdict(list)
    for token, donor in donors.items():
        if donor//2 in selected:
            children[donor//2].append(token//2)
    return cohort.Cohort(archive, pairs, selected, {}, children), matches, original['native']


def record(folder):
    folder = private_work(folder, empty=True)
    group, _, pins = select()
    first = None
    for mode in observer.n.d5.MODES:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stamp, tape, births = observer.observe(Path(tmp), mode, group)
        check(stamp == pins['sources'][mode] and digest(births) == pins['births'],
              'archived source or birth clock drift')
        if first is None:
            first = (tape, births)
        check(first == (tape, births), 'choice history drift')
    meta = dict(pins, active=digest(tape))
    for name, payload in [('active', tape), ('births', births), ('native.json', json.dumps(meta).encode())]:
        with (folder/name).open('xb') as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(payload)
    print('Both historical builds agreed on', len(tape.splitlines()), 'decisions.')


def read(work, folder):
    work, folder = validate_work(work), private_work(folder)
    group, matches, pins = select()
    meta, born, lives = decisions.read(folder, group)
    check(meta['sources'] == pins['sources'] and meta['births'] == pins['births'], 'native identity')
    for row in matches:
        uid = row['child']
        trace = lives[uid]
        check(born[uid] == row['birth'] and len(trace) == row['lifetime'] == row['death']-born[uid]
              and not trace[-1].energy and all(step.energy > 0 for step in trace[:-1]), 'exposure')
    # The original witness kept the first 305 choices and a digest of its entire life.
    witness = json.loads((work/'native.json').read_bytes())
    lines = [line for line in (folder/'active').read_bytes().splitlines(keepends=True)
             if int(line.split(None, 1)[0]) == UID]
    check(digest(b''.join(lines)) == witness['full']
          and b''.join(lines[:305]) == (work/'inputs.txt').read_bytes(), 'selected history drift')
    return group, lives, meta


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--observations', required=True, type=Path, help='fresh private external directory')
    record(cli.parse_args().observations)
