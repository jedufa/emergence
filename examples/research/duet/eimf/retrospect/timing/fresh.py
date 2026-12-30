"""Prospective paired check of long-term family presence for natural tracker gains."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import sqrt
import subprocess

from ...records import digest, integer, require
from . import source

FRESH_INPUTS = {
    **source.INPUTS,
    'FRESH_PLAN.md': '16a13dbc5939eedefa4e5268942c883a5359fac70ce54996e0dd170b2a30c19b',
    'fresh.cpp': 'eb6a1621894dcadc76036316f4789b733fe65b18c23b532b57e7a067789297ec',
}

PAIRS = 1024
REPEATS = 16
AGES = (4096, 65536)


def capture(binary, index):
    integer(index, 0, PAIRS-1)
    return subprocess.run([binary, str(index)], check=True, capture_output=True, timeout=300).stdout


def decode(raw, index):
    integer(index, 0, PAIRS-1)
    donor, host = 18075024+index, 18074000+index
    rows = raw.splitlines(keepends=True)
    require(len(rows) >= 13 and rows[:6] == rows[6:12], 'fresh snapshot mismatch')
    populations = []
    for pos, line in enumerate(rows[:6]):
        numbers = list(map(int, line.split()[:6]))
        require(numbers[:4] == [donor if pos < 3 else host, 1, 1, source.CUTS[pos % 3]],
                'invalid fresh origin or cut')
        populations.append(integer(numbers[5], 0, 256))
    fields = rows[12].split()
    require(fields[:3] == [b'F', str(donor).encode(), str(host).encode()], 'unexpected assignment')
    g = None if fields[3:] == [b'0'] else source._gain(list(map(int, fields[3:])))
    eligible = bool(g and populations[3] and populations[5])
    require(len(rows) == 13 + (2*REPEATS if eligible else 0), 'missing or unexpected fresh futures')
    trials = []
    for pos, line in enumerate(rows[13:]):
        row = line.split()
        age, tape = divmod(pos, REPEATS)
        require(len(row) == 22 and row[0] == b'Y' and list(map(int, row[1:3])) == [AGES[age], tape],
                'fresh age or replicate mismatch')
        values = list(map(int, row[3:]))
        for offset in range(0, 18, 6):
            early = source._endpoint(values[offset:offset+3], edited=offset == 0)
            late = source._endpoint(values[offset+3:offset+6], edited=offset == 0)
            require(all(not new or old for old, new in zip(early, late)), 'family resurrection')
        integer(values[-1], 0, 256)
        trials.append(values)
    return dict(donor=donor, recipient=host, raw_sha256=sha256(raw).hexdigest(),
                census_sha256=sha256(b''.join(rows[:6])).hexdigest(),
                populations=populations, gain=g, trials=trials)

def _contrast(trials, a, b):
    """Integer numerators and variance components. One average per independent pair."""
    differences = []
    left = right = both = 0
    for series in trials:
        score = 0
        for row in series:
            x, y = bool(row[a]), bool(row[b])
            left += x
            right += y
            both += x and y
            score += x - y
        differences.append(score)
    n = len(differences)
    m = len(trials[0]) if n else 0
    require(all(len(s) == m for s in trials), 'unequal trial counts')
    total = sum(differences)
    spread = n * sum(d*d for d in differences) - total*total
    se = sqrt(spread/(n-1))/(n*m) if n > 1 else None
    mean = total/(n*m) if n else None
    return dict(pairs=n, trials=n*m, left=left, right=right, both=both,
                mean=mean, standard_error=se,
                interval=[mean-1.96*se, mean+1.96*se] if se is not None else None)


def _at_age(trials, offset):
    return dict(edited_minus_parent=_contrast(trials, offset, offset+6),
                silent_minus_parent=_contrast(trials, offset+12, offset+6),
                edited_continuous=sum(bool(r[offset+1]) for series in trials for r in series),
                edited_founder_alive=sum(bool(r[offset+2]) for series in trials for r in series))


def _diagnostics(trials, offset):
    young = [s[:REPEATS] for s in trials]
    late = [s[REPEATS:] for s in trials]
    paired = [[early+old for early, old in zip(y, l)] for y, l in zip(young, late)]
    return dict(combined=_at_age(trials, offset), young=_at_age(young, offset),
                mature=_at_age(late, offset),
                young_minus_mature_edited=_contrast(paired, offset, offset+19),
                young_minus_mature_parent=_contrast(paired, offset+6, offset+25))


def summarize(pairs, details):
    require([p['donor'] for p in pairs] == list(range(18075024, 18075024+PAIRS)) and
            all(p['recipient'] == p['donor']-PAIRS for p in pairs), 'missing or misordered pairs')
    gains = [p for p in pairs if p['gain']]
    trials = [p['trials'] for p in gains if p['trials']]
    require(all(len(series) == 2*REPEATS for series in trials), 'incomplete paired futures')
    long_term = _diagnostics(trials, 3)
    effect = long_term['combined']['edited_minus_parent']
    decision = 'UNRESOLVED'
    if effect['pairs'] >= 150:
        if effect['interval'][0] > 0.02:
            decision = 'ABOVE_TARGET'
        elif effect['interval'][1] < 0.02:
            decision = 'BELOW_TARGET'
    report = dict(status='COMPLETE', scope='prospective_four_row_introductions',
                  sources=FRESH_INPUTS, pairs_sha256=digest(pairs),
                  assigned=len(pairs), snapshots_checked=6*len(pairs),
                  gains=len(gains), no_gain=len(pairs)-len(gains),
                  unavailable_background=len(gains)-len(trials), eligible=len(trials),
                  primary='edited_minus_parent_family_at_4096', target=0.02, decision=decision,
                  follow_4096=long_term, follow_512=_diagnostics(trials, 0))
    if details:
        report['layout'] = dict(order='young then mature, 16 tapes per age, indexed from zero',
                                arms=['edited', 'parent', 'silent'], ticks=[512, 4096],
                                fields=['family', 'continuous_tracker', 'entrant_alive'],
                                last='control population at 512')
        report['pairs'] = pairs
    return report


def build(jobs=1, details=False):
    """Execute the fixed assignment. An incomplete result cannot cross the decision boundary."""
    integer(jobs, 1, 8)
    try:
        with source.compiled(fresh=True) as (binary, _), ThreadPoolExecutor(jobs) as workers:
            def one(i):
                return decode(capture(binary, i), i)
            return summarize(list(workers.map(one, range(PAIRS))), details)
    except ValueError as exc:
        return dict(status='UNKNOWN', reason=str(exc))
