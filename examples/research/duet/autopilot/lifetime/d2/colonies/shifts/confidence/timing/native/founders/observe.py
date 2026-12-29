"""Read existing public W32 decision records on the actual active paths only."""
from argparse import ArgumentParser
from collections import Counter
import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from .. import public_replay as public
from ..public_replay import require

HERE = Path(__file__).resolve().parent
TAGS = ('a1155', 'b1155', 'x1155')
PRIOR = ('first_decision', 'zero_only', 'positive_only', 'negative_only', 'both_signs')
CUES = ('visible_only', 'blank_only', 'both_kinds')
EVENT = struct.Struct('<8i')


@dataclass
class Life:
    uid: int
    table: bytes
    decisions: int = 0
    state: int = 0
    signed: int = 0
    signs: int = 0
    cues: int = 0
    changed: bool = False

    def observe(self, record, t):
        clock, cue, feedback, before, after, action, alternate, _energy = record
        require(clock == self.decisions and cue in (-1, 0, 1)
                and feedback in (-1, 0, 1) and (not feedback or action == 5),
                'invalid public event')
        require(before == self.state and 0 <= after < 8 and
                self.table[9*before+3*(cue+1)+feedback+1] == after, 'broken founder state')
        require(0 <= action < 7 and 0 <= alternate < 7 and (before or action == alternate),
                'invalid readout comparison')
        if action != alternate:
            t['all_differences'] += 1
            if not self.changed:
                prior = 1+self.signs if self.decisions else 0
                t[PRIOR[prior]] += 1
                if self.signed:
                    t[CUES[self.cues-1]] += 1
                    t['two_or_more'] += self.signed >= 2
                self.changed = True
        # The harvest is downstream of this action, never prior evidence for it.
        if feedback:
            t['ever_signed'] += self.signed == 0
            t['signed_harvests'] += 1
            t['blank_harvests'] += cue == 0
            self.signed += 1
            self.signs |= 1 if feedback > 0 else 2
            self.cues |= 1 if cue else 2
        self.state = after
        self.decisions += 1
        t['decisions'] += 1


def still(words, ids, slot, uid):
    return bool(words[slot//32] & (1 << (slot % 32))) and ids[slot] == uid


def world(lib, req, origin, expected):
    from examples.research.duet.shared import checkpoint as cp, runner, science

    config = runner.configuration(req, origin, 'active')
    batch = runner.Batch([config])
    lib.founders(*batch.lanes[0])
    words = (ct.c_uint32*16).from_buffer(batch.rows, cp.LAYOUT['alive'][0])
    ids = (ct.c_uint64*512).from_buffer(batch.rows, cp.LAYOUT['uid'][0])
    require(sum(w.bit_count() for w in words) == 256 and
            all(still(words, ids, j, j+1) for j in range(256)), 'founder identity')
    start = cp.LAYOUT['genome'][0]-cp.ROW
    lives = {j: Life(j+1, batch.overlays[start+96*j:start+96*(j+1)]) for j in range(256)}
    off = cp.LAYOUT['decision'][0]-cp.ROW
    model = science.semantic_sha256(req)
    t = Counter()
    cursor = 0
    for target in [*req['checkpoint_ticks'], req['total_ticks']]:
        while cursor < target and lives:
            require(lib.serial(*batch.lanes[0], 1) == 0, 'public serial tick')
            for j, life in list(lives.items()):
                # decision[] retains the pre-birth event even after fatal same-slot reuse.
                life.observe(EVENT.unpack_from(batch.overlays, off+j*EVENT.size), t)
                if not still(words, ids, j, life.uid):
                    t['dead'] += 1
                    t['dead_no_difference'] += not life.changed
                    del lives[j]
            cursor += 1
        if cursor < target:
            require(lib.serial(*batch.lanes[0], target-cursor) == 0, 'remaining ticks')
            cursor = target
        state = batch.state(0)
        if target in req['checkpoint_ticks']:
            blob = cp.seal(state, public.PUBLIC, model, target)
            require(sha256(blob).hexdigest() == expected['checkpoints'][str(target)],
                    'local checkpoint mismatch')
            batch.replace(0, cp.restore(blob, public.PUBLIC, model, target, config))
    require(sha256(state).hexdigest() == expected['digest'], 'local terminal mismatch')
    t['alive'] = len(lives)
    t['alive_no_difference'] = sum(not life.changed for life in lives.values())
    require(t['dead']+t['alive'] == 256 and
            sum(t[k] for k in PRIOR)+t['dead_no_difference']+t['alive_no_difference'] == 256,
            'founder accounting')
    require(sum(t[k] for k in PRIOR[2:]) == sum(t[k] for k in CUES), 'exposure accounting')
    return t


def panel(lib, req, rows):
    active = {w['origin']: w for w in rows if w['arm'] == 'active'}
    origins, total, majorities = {}, Counter(), Counter()
    columns = [*PRIOR, 'dead_no_difference', 'alive_no_difference', *CUES, 'two_or_more',
               'dead', 'alive', 'decisions', 'all_differences', 'ever_signed',
               'signed_harvests', 'blank_harvests']
    for origin in req['origins']:
        counts = world(lib, req, origin, active[origin])
        origins[str(origin)] = [counts[k] for k in columns]
        total.update(counts)
        early = sum(counts[k] for k in PRIOR[:2])
        late = sum(counts[k] for k in PRIOR[2:])
        if early + late == 0:
            majorities['none'] += 1
        else:
            majorities['before' if early > late else 'after' if early < late else 'tie'] += 1
    return dict(columns=columns, by_origin=origins, totals={k: total[k] for k in columns},
                origin_majority={k: majorities[k] for k in ('before', 'after', 'tie', 'none')},
                verified_local_endpoints=len(active))


def run(gcc14):
    from examples.research.duet.shared import runner, science

    ordinary = {tag: public.ordinary(tag, gcc14) for tag in public.FILES}
    gate = {tag: public.verify(*public.load(tag), rows) for tag, rows in ordinary.items()}
    with TemporaryDirectory() as work, patch.object(runner, 'CXX', 'g++-14' if gcc14 else runner.CXX):
        end = time.monotonic()+240
        lib = runner.library(runner.build(Path(work), False, lambda: end-time.monotonic()), False)
        result = {tag: panel(lib, public.load(tag)[0], ordinary[tag]) for tag in TAGS}
    require(science.source_sha256() == public.PUBLIC, 'source drift')
    return dict(public_source=public.PUBLIC, ordinary=gate, observed=result)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--gcc14', action='store_true')
    args = parser.parse_args()
    require(run(args.gcc14) == json.loads((HERE/'results.json').read_bytes()), 'results differ')
    print('Four ordinary terminal comparisons and all 192 active founder replays match.')
