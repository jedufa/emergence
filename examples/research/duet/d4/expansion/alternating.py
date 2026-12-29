"""Census existing CPU frames without extracting files or running a world.

Run as a module with BLOCK ROOT OUT. ROOT has blocks/BLOCK.tar.zst and
ledgers/BLOCK. Use 'pool' for BLOCK only after all 16 aggregates exist.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tarfile

from .. import audit, campaign, paired, run as r
from ..subjects_audit import decode, length, sign
from . import ledger

PHASES = ('entry', 'normal')
SCREENS = ('any', 'pair', 'positive_pair', 'same_motor_pair')
STATES = ('empty', 'absent', 'present')


def matches(b, h):
    """Signed inputs and self links are ternary. Motor contrasts use full weights."""
    senses = []
    for j in range(len(h)):
        p = length(j)
        s = sign(b[p])
        if (s*(b[p+7]-b[p+2]) > 0 and b[p+9+2*j] < 0
                and not any(b[p+9:p+9+2*j:2])):
            senses.append(s)
    pair = len(h) == len(senses) == 2 and senses[0] == senses[1]
    if pair:
        r.require(h[0] == h[1], 'unequal recurrent states')
    return dict(rows=len(senses), any=bool(senses), pair=pair,
                positive_pair=pair and senses[0] > 0,
                same_motor_pair=pair and b[2:9] == b[12:19])


def census(frame, digest, reference):
    r.require(sha256(frame).hexdigest() == digest, 'frame identity')
    roster = decode(frame)
    result = dict(alive=len(roster), nonempty=0, wide=0, overlap=0, rows=0,
                  **dict.fromkeys(SCREENS, 0))
    for b, h, _ in roster.values():
        hits = matches(b, h)
        wide = bool(ledger.targets(b, len(h)))
        result['nonempty'] += bool(h)
        result['wide'] += wide
        result['overlap'] += hits['any'] and wide
        for key, n in hits.items():
            result[key] += n
    r.require(all(result[k] == int(reference[k]) for k in ('alive', 'nonempty', 'wide')),
              'population or comparator count')
    return result


def read_frames(stream, block, rows, records):
    """Strict allowlist, one frame in memory. All other tar payloads are skipped."""
    expected = {f'cases/{i:06}/native/{phase}': (i, phase, 2*i+j)
                for i in range(len(rows)) for j, phase in enumerate(PHASES)}
    cells = {}
    with tarfile.open(fileobj=stream, mode='r|') as src:
        for member in src:
            path = member.name.removeprefix('./').removeprefix('blocks/'+block+'/')
            if path not in expected:
                continue
            i, phase, q = expected[path]
            r.require((i, phase) not in cells and member.isreg()
                      and 265472 <= member.size <= 524288, 'duplicate or invalid frame')
            with src.extractfile(member) as f:
                cells[i, phase] = census(f.read(), rows[i][phase+'_sha256'], records[q])
    r.require(len(cells) == len(expected), 'incomplete frames')
    return [tuple(cells[i, p] for p in PHASES) for i in range(len(rows))]


def table(pairs, key):
    """Rows index the first census, columns the second. Retain all nine cells."""
    def label(x):
        return 'empty' if not x['alive'] else 'present' if x[key] else 'absent'
    cells = {a: dict.fromkeys(STATES, 0) for a in STATES}
    for x, y in pairs:
        cells[label(x)][label(y)] += 1
    return cells


def trajectory(worlds, key):
    changes = dict(rise=0, tie=0, fall=0)
    for x, y in worlds:
        r.require(x['alive'] or not y['alive'], 'occupancy after extinction')
        if y['alive']:
            change = y[key]*x['alive'] - x[key]*y['alive']
            changes['rise' if change > 0 else 'fall' if change < 0 else 'tie'] += 1
    return dict(entry_to_normal=table(worlds, key), survivor_share=changes)


def population(xs):
    out = {k: sum(x[k] for x in xs) for k in xs[0]}
    out['occupied'] = sum(bool(x['alive']) for x in xs)
    out['carrier_worlds'] = {k: sum(x[k] > 0 for x in xs) for k in SCREENS}
    out['all_carriers'] = {k: sum(x['alive'] == x[k] > 0 for x in xs) for k in SCREENS}
    return out


def summarize(worlds):
    # ledger.check verifies the two arms occur in this order within each founder.
    r.require(worlds and len(worlds) % 2 == 0, 'paired input')
    fixed, moving = worlds[::2], worlds[1::2]
    out = dict(founders=len(fixed), arms={}, static_to_moving={})
    for arm, pairs in zip(paired.ARMS, (fixed, moving), strict=True):
        out['arms'][arm] = dict(entry=population([x for x, _ in pairs]),
                                normal=population([y for _, y in pairs]),
                                changes={k: trajectory(pairs, k) for k in SCREENS})
    for j, phase in enumerate(PHASES):
        pairs = [(x[j], y[j]) for x, y in zip(fixed, moving, strict=True)]
        out['static_to_moving'][phase] = {k: table(pairs, k) for k in SCREENS}
    return out


def inputs(folder, block):
    return dict(block=block, results_sha256=r.digest(folder/'results.csv'),
                circuits_sha256=r.digest(folder/'circuits.csv'))


def collect(root, block):
    folder = root/'ledgers'/block
    binding = inputs(folder, block)
    records = ledger.check(folder, block)
    rows = audit.rows(folder/'results.csv')
    archive = root/'blocks'/(block+'.tar.zst')
    with subprocess.Popen(['zstd', '-qdc', '--', archive], stdout=subprocess.PIPE) as proc:
        worlds = read_frames(proc.stdout, block, rows, records)
        while proc.stdout.read(65536):
            pass
        r.require(proc.wait() == 0, 'incomplete archive')
    r.require(binding == inputs(folder, block), 'ledger changed')
    return dict(binding, counts=summarize(worlds))


def combine(items):
    if isinstance(items[0], dict):
        r.require(all(x.keys() == items[0].keys() for x in items), 'aggregate schema')
        return {k: combine([x[k] for x in items]) for k in items[0]}
    r.require(all(type(x) is int and x >= 0 for x in items), 'count')
    return sum(items)


def pool(root, folder):
    blocks, summaries = {}, []
    for block in campaign.BLOCKS:
        file = folder/(block+'.json')
        record = r.assist.load(file)
        counts = record.pop('counts')
        r.require(record == inputs(root/'ledgers'/block, block) and counts['founders'] == 128,
                  'wrong block or assignment count')
        blocks[block] = r.digest(file)
        summaries.append(counts)
    return dict(blocks=blocks, counts=combine(summaries))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('block', choices=(*campaign.BLOCKS, 'pool'))
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    root, dest = args.root.resolve(), args.out.resolve()
    file = dest/(args.block+'.json')
    r.require(not dest.is_relative_to(r.REPO) and not file.exists(), 'new external output required')
    result = pool(root, dest) if args.block == 'pool' else collect(root, args.block)
    dest.mkdir(exist_ok=True, parents=True)
    r.emit(file, result)
    print(args.block, result['counts']['founders'], 'founders', r.digest(file))
