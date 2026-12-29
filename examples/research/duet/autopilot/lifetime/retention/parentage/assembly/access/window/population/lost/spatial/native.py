"""Reproduce pre-birth mating censuses in both archived builds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

from .. import native as losses
from ...local import native as census

n, check, digest = losses.n, losses.check, losses.digest
HERE = Path(__file__).resolve().parent
PLAN = census.HERE/'OFFSETS.md'


def inputs(work):
    cases, records, receipt = losses.read(work)
    prior = json.loads((losses.HERE/'results.json').read_bytes())
    check(prior['evidence_sha256'] == receipt, 'loss cohort drift')
    observer = json.loads((census.HERE/'results.json').read_bytes())['native']
    check(census._hash(census.HERE/'observe.hpp') == observer['observer_sha256'],
          'different mating observer')
    meta = dict(population_sha256=receipt, sources=observer['sources'],
                plan_sha256=digest(PLAN.read_bytes()), records={})
    check(set(meta['sources']) == set(n.d5.MODES) and len(set(meta['sources'].values())) == 2,
          'independent mating observers')
    return cases, records, meta


def build(root, mode, expected):
    """Compile the identical observer once per mode, reusing it for every origin."""
    def patch(cu, header, directory, alternate):
        n.customize(cu, header, directory, alternate)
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
        cu.write_text(edit(cu, cu.read_text(), before, before+'\n'+(census.HERE/'observe.hpp').read_text()))
    exe = n.opening.build(root, mode, n.a.HERE/'depth.cpp', customize=patch)
    check(n.a.source(exe) == expected, 'spatial observer drift')
    return exe


def capture(exe, case, births):
    row, ref, archive = case
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        base = Path(tmp)/'archive'
        flow, _ = n.capture(exe, base, row, ref)
        check(digest(flow) == archive['native_sha256'], 'archived donations')
        events = n.PARENTS.iter_unpack(base.with_suffix('.parents').read_bytes())
        check(births == b''.join(n.PARENTS.pack(*r) for r in events if r[0] > census.START),
              'birth clock or parents')
        return base.with_suffix('.spatial').read_bytes()


def observe(work, spatial, workers=3):
    folder = census.private_work(spatial, empty=True)
    cases, records, meta = inputs(work)
    check(1 <= workers <= 4, 'use one to four parallel replays')
    for mode in n.d5.MODES:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            exe = build(Path(tmp), mode, meta['sources'][mode])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                tasks = pool.map(lambda case, rec: capture(exe, case, rec[1]), cases, records)
                for index, raw in enumerate(tasks, 1):
                    name = f'{index:02d}.bin'
                    if mode == n.d5.MODES[0]:
                        losses.write(folder/name, raw)
                        meta['records'][name] = digest(raw)
                    else:
                        check((folder/name).read_bytes() == raw, 'mating census disagreement')
                    print(mode, index, 'of', len(cases), 'verified', flush=True)
    losses.write(folder/'native.json', losses.source.encode(meta))


def read(work, spatial):
    folder = census.private_work(spatial)
    cases, records, meta = inputs(work)
    paths = []
    for index in range(1, len(cases)+1):
        path = folder/f'{index:02d}.bin'
        check(not path.is_symlink() and path.is_file(), 'missing census')
        meta['records'][path.name] = census._hash(path)
        paths.append(path)
    path = folder/'native.json'
    check(not path.is_symlink() and path.read_bytes() == losses.source.encode(meta),
          'private mating records drift')
    return zip(cases, records, paths, strict=True), digest(path.read_bytes())


def frames(stream, end):
    """Use the original binary format, including the final empty census."""
    for expected in range(census.START+1, end+1):
        head = stream.read(census.HEADER.size)
        check(len(head) == census.HEADER.size, 'partial census')
        tick, first, threshold, count = census.HEADER.unpack(head)
        check(tick == expected and threshold == 60 and count <= 512 and
              (count == 0) == (tick == end), 'clock, threshold or extinction drift')
        data = stream.read(count*census.ACTOR.size)
        check(len(data) == count*census.ACTOR.size, 'partial roster')
        yield tick, first, tuple(census.ACTOR.iter_unpack(data))
    check(not stream.read(1), 'extra census')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='verified loss records')
    cli.add_argument('--spatial', type=Path, required=True, help='empty private external directory')
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    observe(args.work, args.spatial, args.workers)
