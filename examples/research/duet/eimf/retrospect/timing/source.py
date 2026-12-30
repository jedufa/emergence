"""Reconstruct trusted D2 inputs and decode deterministic, branch-indexed receipts."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ...records import integer, require
from ..d2.fork import PINS
from ..d2.machine import canonical, compare, identity
from ..d2.replay import BASE, INDEX_SHA, SOURCE_SHA, Unavailable, pins

HERE = Path(__file__).resolve().parent
TRIAL_SHA = '2d9336cc2742c1baff4ec6dcb106d4f8bcf9d44218a486fff5ca90bf77bccc8f'
PLAN_SHA = '6104dea39dac2429adf16dd54271f1dc83a344a735a021e6175af3d90ee9b881'
INPUTS = {'sim.cpp': SOURCE_SHA, 'source.hpp': PINS['source.hpp'], 'trial.cpp': TRIAL_SHA,
          'PLAN.md': PLAN_SHA, 'census.sha256': INDEX_SHA}
TRANSPLANT_INPUTS = {
    **INPUTS,
    'transplant.cpp': 'b6bd8680fec8d38d107678c508ba059e42deae9de464540cd2ee0bfb4bc33e93',
    'divergence.hpp': 'e47e45e238eaae0a6ea9f42fea7f7511a32ff1cdc39c9a2bf242bf0231a1afd8',
    'TRANSPLANT.md': '8231d65d0b79460c0ac2a3e41ed9da95b17cf4447e9e2f968c145e1ba1081e78',
}
CUTS = (4096, 16384, 65536)
REPEATS = 32
FOLLOW = 512
PANELS = {'primary': range(7000512, 7001024), 'repeat': range(6000256, 6000512)}
TARGETS = {canonical(f'tracker:{i}'): i for i in range(4)}
ZERO = [0, 0, 0]


def recipient(donor):
    if type(donor) is int:
        for panel in PANELS.values():
            if donor in panel:
                return donor - len(panel)
    raise ValueError('expected a donor in one of the frozen timing panels')


@contextmanager
def compiled(*, transplant=False, displacement=False, fresh=False, vanished=False):
    """Only build the pinned sources. Read the independent archive index once."""
    try:
        index = pins()
        with TemporaryDirectory(prefix='d2-timing-') as name:
            folder = Path(name)
            require(sum((transplant, displacement, fresh, vanished)) <= 1, 'select one driver')
            inputs = INPUTS
            program = 'trial.cpp'
            if vanished:
                from .vanished import LOST_INPUTS
                inputs, program = LOST_INPUTS, 'vanished.cpp'
            if fresh:
                from .fresh import FRESH_INPUTS
                inputs, program = FRESH_INPUTS, 'fresh.cpp'
            if transplant:
                inputs, program = TRANSPLANT_INPUTS, 'transplant.cpp'
            if displacement:
                from .displacement import DISPLACEMENT_INPUTS
                inputs, program = DISPLACEMENT_INPUTS, 'displacement.cpp'
            for path, digest in inputs.items():
                root = (BASE / 'fixtures' if path in ('sim.cpp', 'source.hpp', 'census.sha256')
                        else HERE)
                raw = (root / path).read_bytes()
                require(sha256(raw).hexdigest() == digest, f'timing input mismatch in {path}')
                if path.endswith(('.cpp', '.hpp')):
                    (folder / path).write_bytes(raw)
            helper = folder / 'trial'
            subprocess.run(['c++', '-std=c++17', '-O3', folder / program, '-o', helper],
                           check=True, capture_output=True, timeout=180)
            yield helper, index
    except (OSError, Unavailable, subprocess.SubprocessError) as exc:
        raise ValueError('timing evidence unavailable, check archive and C++17 compiler') from exc


def replay(driver, donor):
    helper, index = driver
    raw = subprocess.run([helper, str(donor), str(recipient(donor))], check=True,
                         capture_output=True, timeout=180).stdout
    return decode(raw, index, donor)


def _endpoint(values, edited=True):
    family, chain, root = values
    integer(family, 0, 256)
    integer(root, 0, min(family, 1))
    integer(chain, root if edited else 0, family if edited else 0)
    return values


def _gain(fields, *, candidate=None):
    (serial, parent, born, before, edited, silent, sign, rule, slot, options, survived,
     alt, alt_survived, end, reason, replacement, *outcomes) = fields
    require(256 < serial and 0 < parent < serial and sign in (-1, 1) and rule in (0, 1),
            'invalid D2 gain')
    integer(born, 1, CUTS[-1])
    integer(slot, 0, 255)
    integer(options, 1, 256)
    integer(survived, 0, 1)
    integer(alt_survived, 0, 1)
    require((alt == -1 and not alt_survived) if options == 1 else (0 <= alt < 256 and alt != slot),
            'illegal alternative placement')
    require((not end and not reason) or (born <= end <= CUTS[-1] and reason in (1, 2)),
            'invalid end of life')
    require((replacement > serial if reason == 2 else not replacement) and
            bool(survived) == (end != born) and (end != born or reason == 2),
            'invalid displacement')
    after = outcomes[:3]
    last = _endpoint(outcomes[3:])
    require(last[2] == int(not end), 'terminal entrant mismatch')
    if born + FOLLOW > CUTS[-1]:
        require(after == [-1] * 3, 'missing censoring marker')
        after = None
    else:
        _endpoint(after)
        require(after[2] == int(not end or end > born + FOLLOW) and
                (after[0] or not last[0]) and (after[1] or not last[1]),
                'historical interval mismatch')

    # Cross-check the direct C++ matcher with a minimized action graph and
    # a second product walk. The negative control is silent at birth.
    graph, base = canonical(edited), canonical(before)
    targets = TARGETS if candidate is None else {canonical(candidate): candidate}
    j = next(i for i in range(12) if i % 3 == 1 or not (before >> i & 1))
    require((before ^ edited).bit_count() == 1 and graph in targets and base not in targets
            and before ^ silent == 1 << (14 + 4*j) and canonical(silent) == base,
            'invalid one-bit edit, target or silent control')
    target = f'tracker:{targets[graph]}' if candidate is None else candidate
    witness = compare(before, edited)
    block = compare(before, edited, 'block')
    require(block['verdict'] in ('MATCH', 'DIFFERENT'), 'incomplete block comparison')
    require(compare(target, edited)['verdict'] == 'MATCH' and witness['verdict'] == 'DIFFERENT',
            'unverified action rule or parent distinction')
    return dict(serial=serial, parent=parent, tick=born, sign=sign, regime=rule,
                parent_word=str(before), word=str(edited), silent_word=str(silent),
                edited_bit=(before ^ edited).bit_length() - 1, target=target,
                rule_id=identity(graph, 'free'), shortest_difference=witness['witness'],
                shortest_block_difference=block.get('witness'),
                options=options, slot=slot, alternate_slot=None if alt < 0 else alt,
                end=end or None, cause=('censored', 'energy', 'displaced')[reason],
                overwritten_by=replacement or None, elapsed=(end or CUTS[-1]) - born,
                survived_placement=bool(survived),
                survived_alternate=None if alt < 0 else bool(alt_survived),
                after_512=after, terminal=last)


def decode(raw, index, donor):
    """Reject partial, reordered or mismatched replays before using their values."""
    other = recipient(donor)
    rows = iter(raw.splitlines(keepends=True))
    for origin in (donor, other):
        census = [next(rows, b'') for _ in CUTS]
        require(sha256(b''.join(census)).hexdigest() == index.get(origin),
                f'archived census mismatch for pool {origin}')
    available = [cut for cut, row in zip(CUTS, census) if int(row.split()[5])]

    def read(label):
        line = next(rows, b'').split()
        require(line and line[0] == label, 'missing or misordered timing row')
        return list(map(int, line[1:]))

    pair = dict(donor=donor, recipient=other, donor_sha256=index[donor], recipient_sha256=index[other],
                raw_sha256=sha256(raw).hexdigest(), available=available, gain=None)
    fields = read(b'G')
    require(fields[:2] == [donor, other], 'unexpected timing pair')
    if fields[2:] == [0]:
        require(next(rows, None) is None, 'unexpected trials without a gain')
        return pair

    g = pair['gain'] = _gain(fields[2:])
    placements = pair['placements'] = {}
    for key, slot, retained in (('actual', g['slot'], g['survived_placement']),
                                ('alternate', g['alternate_slot'], g['survived_alternate'])):
        if slot is None:
            continue
        dest, resident, overwritten, *endpoints = read(b'S')
        require(dest == slot and 0 <= resident < g['serial'] and
                (overwritten == 0 if retained else overwritten > g['serial']),
                'placement mismatch')
        edit, parent = _endpoint(endpoints[:3]), _endpoint(endpoints[3:], False)
        require(retained or edit == parent == ZERO, 'kin from overwritten proposal')
        if key == 'actual':
            require(edit == g['terminal'] and
                    (retained or overwritten == g['overwritten_by']), 'suffix mismatch')
        placements[key] = dict(slot=slot, resident=resident or None, overwritten_by=overwritten or None,
                               recorded_stream=dict(edited=edit, parent=parent),
                               fresh=dict(edited=[], parent=[]))
    introductions = pair['introductions'] = {}
    for r in range(REPEATS):
        for arm in placements.values():
            rep, dest, *ends = read(b'P')
            require((rep, dest) == (r, arm['slot']), 'mispaired placement')
            edit, parent = _endpoint(ends[:3]), _endpoint(ends[3:], False)
            require(not arm['overwritten_by'] or edit == parent == ZERO, 'phantom kin')
            arm['fresh']['edited'].append(edit)
            arm['fresh']['parent'].append(parent)
        for cut in available:
            rep, tick, resident, *ends, live = read(b'R')
            require((rep, tick) == (r, cut) and resident >= 0, 'mispaired introduction')
            if not r:
                introductions[str(cut)] = dict(resident=resident or None, edited=[], parent=[],
                                               silent=[], unchanged_live=[])
            arm = introductions[str(cut)]
            require(arm['resident'] == (resident or None), 'recipient drift')
            arm['edited'].append(_endpoint(ends[:3]))
            arm['parent'].append(_endpoint(ends[3:6], False))
            arm['silent'].append(_endpoint(ends[6:], False))
            arm['unchanged_live'].append(integer(live, 0, 256))
    require(next(rows, None) is None, 'unexpected timing rows')
    return pair
