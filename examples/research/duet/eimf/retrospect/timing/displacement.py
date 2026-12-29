"""Enumerate the complete legal support of a later displacing proposal."""
from hashlib import sha256
import subprocess

from ...records import integer, require
from ..d2.machine import canonical, identity
from . import PUBLISHED
from .source import INPUTS, TARGETS, ZERO, _endpoint, compiled
from .transplant import _comparison

DISPLACEMENT_INPUTS = {
    **INPUTS,
    'displacement.cpp': '5a353db08d0e6c4ed87bd3f6fb5987e42dc7d09f8db0e346815e5ecee27bf99c',
    'DISPLACEMENT.md': '4df3add1a0686affb7618fc498609f6d597b3ceae112e5aa159721e6a07c5027',
}
RAW_SHA = '2bdee052a5f3a66ff27ce9e6d6fe9eacbe875916d00405770b6b6dd2977ce17e'
# First gains erased during placement in the two published timing panels.
# Values give the child, parent, tick, destination and displacer.
EVENTS = {
    6000426: (171474, 171163, 52452, 74, 171475),
    7000560: (74126, 73533, 24202, 235, 74128),
    7000862: (64949, 64819, 21856, 54, 64950),
    7000984: (151943, 151643, 50427, 12, 151944),
}


def _outcomes(items, edited, retained):
    after = _endpoint(items[:3], edited)
    terminal = _endpoint(items[3:], edited)
    require((retained or after == ZERO) and (after[0] or not terminal[0]) and
            (after[1] or not terminal[1]) and (after[2] or not terminal[2]),
            'family recovered after loss')
    return dict(after_512=after, terminal=terminal)


def _contrast(cases, endpoint):
    outcomes = [(row['edited'][endpoint], row['parent'][endpoint]) for row in cases]
    return dict(edited_minus_parent=_comparison(outcomes),
                edited_kin=sum(bool(x[0]) for x, _ in outcomes),
                parent_kin=sum(bool(y[0]) for _, y in outcomes),
                edited_continuous=sum(bool(x[1]) for x, _ in outcomes))


def decode(raw, index, details):
    rows = iter(raw.splitlines(keepends=True))

    def read(label):
        row = next(rows, b'').split()
        require(row and row[0] == label, 'unexpected displacement row')
        return list(map(int, row[1:]))

    cases = []
    for donor, event in EVENTS.items():
        census = b''.join(next(rows, b'') for _ in range(3))
        require(sha256(census).hexdigest() == index[donor], 'displacement census mismatch')
        origin, child, parent, tick, slot, later, before, edited, sign, rule = read(b'G')
        require(origin == donor and (child, parent, tick, slot, later) == event
                and tick+512 <= 65536, 'wrong same-tick loss or unavailable follow-up')
        graph = canonical(edited)
        require((edited ^ before).bit_count() == 1 and graph in TARGETS and
                canonical(before) not in TARGETS, 'invalid tracker gain')
        outcomes = []
        for j in range(256):
            dest, resident, retained, *values = read(b'D')
            require(dest == j and resident > 0 and (resident == child) == (dest == slot)
                    and (dest != slot or not retained), 'invalid displacement')
            integer(retained, 0, 1)
            outcomes.append(dict(destination=j, displaced=resident, retained=bool(retained),
                                 edited=_outcomes(values[:6], True, retained),
                                 parent=_outcomes(values[6:], False, retained)))
        require(len({x['displaced'] for x in outcomes}) == 256, 'expected a full pool')
        alternatives = [x for x in outcomes if x['destination'] != slot]
        case = dict(donor=donor, census_sha256=index[donor], serial=child, parent=parent,
                    tick=tick, elapsed=65536-tick, displacer=later, sign=sign, regime=rule,
                    word=str(edited), parent_word=str(before), rule_id=identity(graph, 'free'),
                    observed=outcomes[slot], alternatives=len(alternatives),
                    survived_queue=sum(row['retained'] for row in alternatives),
                    after_512=_contrast(alternatives, 'after_512'),
                    terminal=_contrast(alternatives, 'terminal'))
        if donor == 7000984:
            known = outcomes[140]
            require(known['displaced'] == 151013 and known['edited']['terminal'] == [256, 124, 0]
                    and known['parent']['terminal'] == ZERO, 'known redirection not reproduced')
            case['previously_selected'] = known
        if details:
            case['destinations'] = outcomes
        cases.append(case)
    require(next(rows, None) is None and sha256(raw).hexdigest() == RAW_SHA,
            'displacement receipt mismatch')
    return dict(status='COMPLETE', sources=DISPLACEMENT_INPUTS, raw_sha256=RAW_SHA,
                timing_pairs_sha256=PUBLISHED,
                design='post hoc, fixed historical streams, conditional on one displacement',
                fields=['family', 'continuous_tracker', 'entrant_alive'], cases=cases)


def build(details=False):
    require(type(details) is bool, 'details must be boolean')
    try:
        with compiled(displacement=True) as (helper, index):
            raw = subprocess.run([helper, *map(str, EVENTS)], capture_output=True,
                                 check=True, timeout=3600).stdout
        return decode(raw, index, details)
    except ValueError as exc:
        return dict(status='UNKNOWN', detail=str(exc))
