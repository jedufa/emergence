"""Record only the unchanged historical census at the witness observation point."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from struct import Struct
import tempfile

from ... import native as window
from ...run import observations
from ......witness import family

n, check = window.n, window.check
private_work, digest = window.private_work, window.digest
HERE = Path(__file__).resolve().parent
PLAN = window.HERE/'population/local/PLAN.md'
START, STOP = window.START, window.STOP
HEADER = Struct('<IIHH')
ACTOR = Struct('<HIHBhhI')
CENSUS, BIRTHS = 'mating.bin', 'births.bin'
RECEIPT_SHA256 = '935924439bf3bc51b56357035573e44b6fd9cb75b356923b82825b31bc6cf7c3'


def _hash(path):
    h = sha256()
    with path.open('rb') as raw:
        for chunk in iter(lambda: raw.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _read(stream):
    for expected in range(START+1, STOP+1):
        header = stream.read(HEADER.size)
        check(len(header) == HEADER.size, 'missing mating header')
        tick, next_id, threshold, count = HEADER.unpack(header)
        check(tick == expected and threshold == 60 and 0 <= count <= 512,
              'census clock or dimensions')
        raw = stream.read(count*ACTOR.size)
        check(len(raw) == count*ACTOR.size, 'incomplete mating census')
        yield tick, next_id, threshold, tuple(ACTOR.iter_unpack(raw))
    check(not stream.read(1), 'unexpected trailing census')


def _parents(raw):
    result = defaultdict(list)
    check(len(raw) % n.PARENTS.size == 0, 'partial birth')
    for tick, slot, uid, a, b in n.PARENTS.iter_unpack(raw):
        check(START < tick <= STOP, 'birth outside observation')
        result[tick].append((slot, uid, a, b))
    return {tick: tuple(events) for tick, events in result.items()}


def validate(folder):
    """Check the private receipt, source bindings and both record hashes."""
    folder = private_work(folder)
    for name in ('native.json', CENSUS, BIRTHS):
        path = folder/name
        check(not path.is_symlink() and path.is_file() and
              path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077,
              'private files required')
    raw = (folder/'native.json').read_bytes()
    check(digest(raw) == RECEIPT_SHA256, 'private receipt drift')
    receipt = json.loads(raw)
    check(receipt['plan_sha256'] == _hash(PLAN)
          and receipt['observer_sha256'] == _hash(HERE/'observe.hpp')
          and receipt['transmission_sha256'] == _hash(window.SOURCE)
          and receipt['frames'] == STOP-START, 'observer evidence drift')
    check(set(receipt['sources']) == set(n.d5.MODES) and len(set(receipt['sources'].values())) == 2,
          'independent observers')
    for name in (CENSUS, BIRTHS):
        check(_hash(folder/name) == receipt['records'][name], 'private record drift')
    return receipt


def frames(folder):
    """Yield (tick, next_id, minimum_energy, actors) for all 14,400 ticks.

    Actors are (slot, uid, position, action, energy, signed_trait, partner_uid)
    in slot order. A zero partner denotes no choice.
    """
    validate(folder)
    with (Path(folder)/CENSUS).open('rb') as stream:
        yield from _read(stream)


def births(folder):
    """Map each birth tick to (slot, uid, parent_a, parent_b) tuples in native order."""
    validate(folder)
    return _parents((Path(folder)/BIRTHS).read_bytes())


def _capture(root, mode, row, reference, archive, pins, clock):
    base = root/'archive'

    def patch(cu, header, directory, alternate):
        n.customize(cu, header, directory, alternate)
        check(n.a.source(root/mode) == pins[mode], 'historical source drift')
        # Both edits are applied only in this build's disposable source copy.
        src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
        code = '#include <fstream>\nstatic std::ofstream mating_census;\n' + src.read_text()
        edit = n.opening.replace
        before = '        flow.open(base+".flow");'
        code = edit(src, code, before, before +
                    '\n        mating_census.open(base+".spatial",std::ios::binary); assert(mating_census);')
        before = '    w.flow.close();'
        src.write_text(edit(src, code, before,
                            '    mating_census.close(); assert(mating_census);\n'+before))
        before = '    gate::observe(row, tick, action_get, site_winner_slots, minimum_energy);'
        cu.write_text(edit(cu, cu.read_text(), before, before+'\n'+(HERE/'observe.hpp').read_text()))

    exe = n.opening.build(root, mode, n.a.HERE/'depth.cpp', customize=patch)
    flow, _ = n.capture(exe, base, row, reference)
    check(digest(flow) == archive['native_sha256'], 'historical donations')
    raw = base.with_suffix('.parents').read_bytes()
    events = [r for r in n.PARENTS.iter_unpack(raw) if r[0] > START]
    check(len(events) == len(clock) == len(archive['donors']), 'birth coverage')
    for index, (tick, slot, uid, a, b) in enumerate(events):
        check(uid == archive['first_child']+index and tick == clock[uid] and
              (a, b) == tuple(x//2 for x in archive['donors'][index]), 'clock or parents')
    return n.a.source(exe), base.with_suffix('.spatial'), b''.join(n.PARENTS.pack(*r) for r in events)


def _check_rosters(path, parents, archive, exits, work):
    # Independent prior records give the post-death, pre-birth UID sets.
    _, witness_id, witness, _ = family.load(work)
    people = {uid for uid, _, _ in archive['entry']}
    next_id = archive['first_child']
    actors = empty = 0
    check(len(exits) == STOP-START+1, 'membership record length')
    with path.open('rb') as stream:
        for (tick, first, threshold, rows), line in zip(_read(stream), exits[1:], strict=True):
            step, size, *dead, reused = map(int, line.split())
            check(step == tick and first == next_id, 'roster clock')
            people.difference_update(dead)
            check(len(rows) == len(people) and {r[1] for r in rows} == people, 'roster mismatch')
            if tick == family.TICK:
                check(first == witness_id and tuple(family.Resident(*r) for r in rows)
                      == tuple(witness.values()), 'focal witness mismatch')
            current = parents.get(tick, ())
            for slot, uid, a, b in current:
                check(a in people and b in people and uid == next_id, 'birth transcript drift')
                next_id += 1
            people.update(child[1] for child in current)
            check(len(people) == size, 'settled roster count')
            actors += len(rows)
            empty += not current
    check(people == set(archive['last']) and next_id == archive['first_child']+len(archive['donors']),
          'endpoint drift')
    return dict(actors=actors, ticks_without_births=empty)


def observe(work, membership, folder):
    work, folder = window.validate_work(work), private_work(folder, empty=True)
    check(not folder.is_relative_to(work) and not folder.is_relative_to(Path(membership).resolve()),
          'separate observation directory required')
    _, exits = observations(membership)
    clock = window.verified_births(work)
    ref = json.loads(n.d5.RESULT.read_bytes())
    check(_hash(n.d5.PANEL) == ref['panel_sha256'], 'historical panel')
    row = next(r for r in n.d5.assignments() if int(r['seed']) == window.SEED)
    prior = next(r for r in ref['rows'] if r['seed'] == window.SEED)
    archive = json.loads(window.SOURCE.read_bytes())
    pins = json.loads((n.HERE/'data/results.json').read_bytes())['sources']
    stamps = {}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp)/CENSUS
        for mode in n.d5.MODES:
            with tempfile.TemporaryDirectory(dir=temp) as root:
                stamp, path, events = _capture(Path(root), mode, row, prior, archive, pins, clock)
                if not stamps:
                    path.replace(dest)
                    os.chmod(dest, 0o600)
                    first = events
                else:
                    check(events == first, 'parent disagreement')
                    with dest.open('rb') as left, path.open('rb') as right:
                        for chunk in iter(lambda: left.read(1 << 20), b''):
                            check(chunk == right.read(len(chunk)), 'mating record disagreement')
                        check(not right.read(1), 'longer second build')
                stamps[mode] = stamp
                print(mode, 'verified historical frames, parents and donations', flush=True)
        check(len(set(stamps.values())) == 2, 'distinct observer builds')
        counts = _check_rosters(dest, _parents(first), archive, exits, work)
        receipt = dict(sources=stamps, transmission_sha256=_hash(window.SOURCE),
                       plan_sha256=_hash(PLAN), observer_sha256=_hash(HERE/'observe.hpp'),
                       records={CENSUS: _hash(dest), BIRTHS: digest(first)},
                       frames=STOP-START, births=len(clock), **counts)
        for name, raw in ((BIRTHS, first), ('native.json', (json.dumps(receipt, sort_keys=True)+'\n').encode())):
            with (Path(temp)/name).open('xb') as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(raw)
        for name in (CENSUS, BIRTHS, 'native.json'):
            os.link(Path(temp)/name, folder/name)
    return validate(folder)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='verified witness and assembly records')
    cli.add_argument('--membership', type=Path, required=True, help='verified window roster directory')
    cli.add_argument('--observations', type=Path, required=True, help='empty private directory outside checkout')
    args = cli.parse_args()
    meta = observe(args.work, args.membership, args.observations)
    print(meta['frames'], 'byte-identical mating frames in both historical builds')
