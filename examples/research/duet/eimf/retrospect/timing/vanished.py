"""Follow the first-ranked recurrent lost rule, selected by historical graph census."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess

from ...records import digest, integer, require
from . import source
from .fresh import _contrast

LOST_INPUTS = {
    **source.INPUTS,
    'LOST_PLAN.md': '55a1319d85f3c5a6e6739a8b71ea51b3fbbdef85a5fc97ae6bee45bb6cb6b5a7',
    'vanished.cpp': 'e59bfedb8e9770539bd23ac2c65ae5edad632787dbf87e2e8c5b3516f0c8425f',
}
WORD = 361714333728719372
# Digest of sorted [pool, decimal word, first entrant serial, birth tick] rows
# recovered independently by minimization of all action graphs.
IDENTITIES = 'b10cb6a6a0bcbe8975276616407c236f729c679b9aac59e68a2646e71ce5835c'


def capture(binary, pool):
    return subprocess.run([binary, str(pool)], capture_output=True, timeout=300, check=True).stdout


def decode(raw, index, pool):
    rows = raw.splitlines(keepends=True)
    require(len(rows) >= 4 and sha256(b''.join(rows[:3])).hexdigest() == index[pool],
            'census mismatch')
    values = rows[3].split()
    require(values[:2] == [b'L', str(pool).encode()], 'unexpected pool')
    if values[2:] == [b'0']:
        require(len(rows) == 4, 'unexpected continuations')
        return None
    gain = source._gain(list(map(int, values[2:])), candidate=WORD)
    gain['target'] = str(WORD)
    require(not gain['terminal'][1], 'unexpected continuous family')
    matched = gain['tick'] > 4096 and int(rows[0].split()[5]) and int(rows[2].split()[5])
    ages = [0, 4096, 65536] if matched else [0]
    require(len(rows) == 4 + 32*len(ages), 'missing or unexpected futures')
    trials = []
    for pos, line in enumerate(rows[4:]):
        row = line.split()
        age, tape = divmod(pos, 32)
        require(len(row) == 21 and row[0] == b'V' and list(map(int, row[1:3])) == [ages[age], tape],
                'background or replicate mismatch')
        counters = list(map(int, row[3:]))
        if age == 0 and not gain['survived_placement']:
            require(not any(counters), 'displaced family appeared')
        for offset in range(0, 18, 6):
            early = source._endpoint(counters[offset:offset+3], edited=offset == 0)
            late = source._endpoint(counters[offset+3:offset+6], edited=offset == 0)
            require(all(not new or old for old, new in zip(early, late)), 'family resurrection')
        trials.append(counters)
    return dict(pool=pool, gain=gain, trials=trials, raw_sha256=sha256(raw).hexdigest())

def _counts(groups, offset):
    return dict(edited_minus_parent=_contrast(groups, offset, offset+6),
                silent_minus_parent=_contrast(groups, offset+12, offset+6),
                origins_with_edited_kin=sum(any(row[offset] for row in g) for g in groups),
                origins_with_continuous_rule=sum(any(row[offset+1] for row in g) for g in groups),
                continuous=sum(bool(row[offset+1]) for g in groups for row in g),
                majority=sum(row[offset+1] > 128 for g in groups for row in g),
                all_slots=sum(row[offset+1] == 256 for g in groups for row in g))


def _summary(groups):
    return dict(follow_512=_counts(groups, 0), follow_4096=_counts(groups, 3))


def summarize(results, details):
    from ..d2.lost_rule import accessibility

    require(len(results) == 1536, 'missing origins')
    hits = [r for r in results if r]
    identities = [[r['pool'], r['gain']['word'], r['gain']['serial'], r['gain']['tick']]
                  for r in hits]
    require(digest(identities) == IDENTITIES, 'candidate or first-gain mismatch')
    matched = [r['trials'] for r in hits if len(r['trials']) == 96]
    early = [g[32:64] for g in matched]
    late = [g[64:] for g in matched]
    paired = [[a+b for a, b in zip(y, l)] for y, l in zip(early, late)]
    report = dict(status='COMPLETE', scope='selected_recurrent_lost_rule', sources=LOST_INPUTS,
                  assigned=len(results), rows_matched=len(results)*3, origins=len(hits),
                  representative=str(WORD), identities_sha256=IDENTITIES, records_sha256=digest(hits),
                  displaced_at_birth=sum(not r['gain']['survived_placement'] for r in hits),
                  actual_placement=_summary([r['trials'][:32] for r in hits]),
                  matched=len(matched), young=_summary(early), mature=_summary(late),
                  young_minus_mature_edited_4096=_contrast(paired, 3, 21),
                  accessibility=accessibility([r['gain']['word'] for r in hits], details=details))
    if details:
        report['layout'] = dict(order='birth, then young and mature if available, 32 tapes per age',
                                arms=['edited', 'parent', 'silent'], ticks=[512, 4096],
                                fields=['family', 'continuous_rule', 'entrant_alive'])
        report['records'] = hits
    return report


def build(jobs=1, details=False):
    """Check all assignments, even those without a gain."""
    integer(jobs, 1, 8)
    try:
        with source.compiled(vanished=True) as (binary, index), ThreadPoolExecutor(jobs) as workers:
            def one(pool):
                return decode(capture(binary, pool), index, pool)
            return summarize(list(workers.map(one, sorted(index))), details)
    except ValueError as exc:
        return dict(status='UNKNOWN', reason=str(exc))
