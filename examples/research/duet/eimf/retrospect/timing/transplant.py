"""One post hoc 2 × 4 × 2 factorial with parent and silent controls."""
from itertools import product
from hashlib import sha256
import subprocess

from ...records import integer, require
from ..d2.machine import canonical, compare, identity
from .divergence import explain
from .source import TRANSPLANT_INPUTS, _endpoint, compiled

ORIGINAL_SHA = '8bd25ed01e50cfcd3aa669756d79ba3662994a2552ac39d7c713a387242e2c81'
RAW_SHA = 'df2e183dfd564f0cf8d68dc4378e169d4fe56c77786e4cdeff981e70b600f051'
POOL = 6000154
TIMES = (25817, 40437)
BIRTHS = (80529, 135407)
BODIES = tuple(product((-1, 1), (0, 1)))
REPEATS = 1024
SLOT = 57
EXPECTED = (
    (25817, 80529, 80377, 1079898716631008012, 1151956310668935948, 99, 79802, 80530),
    (40437, 135407, 135306, 1116213679805285132, 1115932204828574476, 57, 135210, 0),
)


def _arrival(row, expected):
    (tick, birth, parent, before, edited, silent, sign, rule, slot, displaced, overwritten,
     resident, *endpoints) = row
    require((tick, birth, parent, before, edited, slot, displaced, overwritten) == expected
            and (sign, rule) == (-1, 1) and resident > 0
            and (resident == birth) == (tick == TIMES[1]), 'birth or resident mismatch')
    graph = canonical(edited)
    bit = next(i for i in range(12) if i % 3 == 1 or not (before >> i & 1))
    require(graph == canonical('tracker:3') and graph != canonical(before)
            and (before ^ edited).bit_count() == 1 and before ^ silent == 1 << (14+4*bit)
            and canonical(silent) == canonical(before), 'birth graph or control mismatch')
    return dict(tick=tick, serial=birth, parent=parent, word=str(edited), parent_word=str(before),
                silent_word=str(silent), edited_bit=(before ^ edited).bit_length() - 1,
                rule_id=identity(graph, 'free'), sign=sign, regime=rule, slot=slot,
                displaced=displaced, overwritten_by=overwritten or None, common_slot_resident=resident,
                after_512=_endpoint(endpoints[:3]), terminal=_endpoint(endpoints[3:]))


def decode(raw, index, repeats=REPEATS):
    rows = iter(raw.splitlines(keepends=True))
    census = b''.join(next(rows, b'') for _ in range(3))
    require(sha256(census).hexdigest() == index[POOL], 'transplant census mismatch')

    def read(label):
        row = next(rows, b'').split()
        require(row and row[0] == label, 'unexpected transplant row')
        return list(map(int, row[1:]))

    births = [_arrival(read(b'B'), entry) for entry in EXPECTED]
    require(births[0]['terminal'] == births[0]['after_512'] == [0, 0, 0]
            and births[1]['terminal'] == [243, 109, 0], 'historical family mismatch')
    proof = compare(births[0]['word'], births[1]['word'])
    require(proof['verdict'] == 'MATCH', 'edited tables do not agree from birth')
    controls = {str(t): [] for t in TIMES}
    cells = {(t, body, b): [] for t, body, b in product(TIMES, BODIES, BIRTHS)}
    for r, tick in product(range(-1, repeats), TIMES):
        i, time, live = read(b'A')
        require((i, time) == (r, tick), 'unpaired transplant sham')
        controls[str(tick)].append(integer(live, 0, 256))
        for body, birth in product(BODIES, BIRTHS):
            i, time, sign, rule, serial, *values = read(b'D')
            require((i, time, (sign, rule), serial) == (r, tick, body, birth),
                    'unpaired transplant')
            cells[tick, body, birth].append([
                _endpoint(values[:3]), _endpoint(values[3:6], False), _endpoint(values[6:], False)])
    supplemental = explain(read, births)
    require(next(rows, None) is None, 'unexpected additional transplant rows')
    if repeats == REPEATS:
        require(sha256(raw.split(b'X ', 1)[0]).hexdigest() == ORIGINAL_SHA
                and sha256(raw).hexdigest() == RAW_SHA, 'transplant replay mismatch')
        mismatches = []
        for tick, body in product(TIMES, BODIES):
            for r in range(repeats):
                outcomes = [cells[tick, body, b][r+1][0] for b in BIRTHS]
                if outcomes[0] != outcomes[1]:
                    mismatches.append((tick, list(body), r, outcomes))
        expected = [(TIMES[0], e['body'], e['stream'], e['observed'])
                    for e in supplemental['traces']]
        require(mismatches == expected, 'traces do not cover the observed exceptions')
    require(cells[TIMES[1], (-1, 1), BIRTHS[1]][0][0] == births[1]['after_512'],
            'failed to reproduce the naturally placed entrant')
    return births, proof, controls, cells, supplemental


def _comparison(pairs):
    counts = dict(left_only=0, right_only=0, both=0, neither=0)
    for left, right in pairs:
        key = ('both' if right[0] else 'left_only') if left[0] else (
            'right_only' if right[0] else 'neither')
        counts[key] += 1
    n = sum(counts.values())
    return dict(**counts, mean=(counts['left_only']-counts['right_only']) / n)


def _summarize(cells):
    early, late = TIMES
    first, second = BIRTHS
    time_effects, tables, contexts = [], [], []
    for body, birth in product(BODIES, BIRTHS):
        a, b = cells[early, body, birth], cells[late, body, birth]
        v = _comparison((y[0], x[0]) for x, y in zip(a, b, strict=True))
        time_effects.append(dict(body=list(body), table=birth, late_minus_early=v))
    for tick, body in product(TIMES, BODIES):
        a, b = cells[tick, body, first], cells[tick, body, second]
        v = _comparison((y[0], x[0]) for x, y in zip(a, b, strict=True))
        tables.append(dict(tick=tick, body=list(body), second_minus_first=v))
    for (tick, body, birth), rows in cells.items():
        v = _comparison((x, y) for x, y, _ in rows)
        silent = _comparison((z, y) for _, y, z in rows)
        contexts.append(dict(tick=tick, body=list(body), table=birth, edited_minus_parent=v,
                             silent_minus_parent=silent,
                             continuous=sum(x[1] > 0 for x, _, _ in rows)))
    return dict(mean_late_minus_early=sum(x['late_minus_early']['mean'] for x in time_effects) / 8,
                timing=time_effects, edited_tables=tables, controls=contexts)


def summarize(decoded, raw, index, details):
    births, proof, controls, cells, supplemental = decoded
    outcomes = [dict(tick=t, body=list(body), table=b, outcomes=v)
                for (t, body, b), v in cells.items()]
    result = dict(status='COMPLETE', pool=POOL, source=TRANSPLANT_INPUTS, census_sha256=index[POOL],
                  raw_sha256=sha256(raw).hexdigest(), slot=SLOT, births=births, proof=proof,
                  post_hoc=supplemental,
                  design='post hoc, one selected world, paired 512-tick family presence',
                  repeats=len(outcomes[0]['outcomes']) - 1, sham_checks=sum(map(len, controls.values())),
                  recorded_stream=_summarize({k: v[:1] for k, v in cells.items()}),
                  fresh=_summarize({k: v[1:] for k, v in cells.items()}))
    if details:
        result.update(order='recorded stream then fresh replicates in ascending order',
                      arms=['edited', 'parent', 'silent'],
                      fields=['family', 'continuous_tracker', 'entrant_alive'],
                      unchanged_live=controls, cells=outcomes)
    return result


def build(details=False):
    require(type(details) is bool, 'details must be boolean')
    try:
        with compiled(transplant=True) as (helper, index):
            raw = subprocess.run([helper, str(REPEATS)], capture_output=True,
                                 check=True, timeout=3600).stdout
        return summarize(decode(raw, index), raw, index, details)
    except ValueError as exc:
        return dict(status='UNKNOWN', pool=POOL, detail=str(exc))
