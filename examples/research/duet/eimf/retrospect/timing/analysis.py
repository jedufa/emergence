"""Descriptive paired estimates. One row of statistics per independent origin pair."""
from collections import Counter
from math import sqrt

from ...records import digest, require
from ..d2.replay import CASE
from .source import CUTS, FOLLOW, INPUTS, REPEATS


def _estimate(rows):
    # Each row has numerator sum(X_ij - Y_ij), j=1..r. Keep integer
    # intermediates, including the variance, until final reporting.
    n = len(rows)
    r = len(rows[0]) if n else 0
    require(all(len(row) == r for row in rows), 'unequal continuation counts')
    differences = [sum(row) for row in rows]
    total = sum(differences)
    spread = n * sum(d*d for d in differences) - total*total
    return dict(pairs=n, continuations=n*r, numerator=total,
                mean=round(total / (n*r), 10) if n else None,
                standard_error=round(sqrt(spread/(n-1))/(n*r), 10) if n > 1 else None,
                positive_pairs=sum(d > 0 for d in differences),
                negative_pairs=sum(d < 0 for d in differences),
                tied_pairs=differences.count(0))


def _presence(endpoints, field=0):
    return [int(e[field] > 0) for e in endpoints]


def _subtract(left, right):
    return [a-b for a, b in zip(left, right, strict=True)]


def _compare(groups):
    """groups contains (left endpoints, right endpoints) for each pair."""
    counts = Counter()
    rows = []
    for left, right in groups:
        a, b = _presence(left), _presence(right)
        rows.append(_subtract(a, b))
        counts.update(zip(a, b))
    return dict(**_estimate(rows), left_only=counts[1, 0], right_only=counts[0, 1],
                both=counts[1, 1], neither=counts[0, 0])


def _arms(groups):
    return dict(edited_minus_parent=_compare((g['edited'], g['parent']) for g in groups),
                edited_continuous=sum(sum(_presence(g['edited'], 1)) for g in groups),
                edited_entrant=sum(sum(_presence(g['edited'], 2)) for g in groups),
                parent_entrant=sum(sum(_presence(g['parent'], 2)) for g in groups))


def _introduction(pairs, cut):
    groups = [p['introductions'][str(cut)] for p in pairs if cut in p['available']]
    return dict(**_arms(groups),
                silent_minus_parent=_compare((g['silent'], g['parent']) for g in groups),
                sham_checks=REPEATS*len(groups),
                unchanged_empty=sum(g['unchanged_live'].count(0) for g in groups),
                slot_occupied=sum(g['resident'] is not None for g in groups))


def _primary(pairs):
    rows = []
    for p in pairs:
        if CUTS[0] in p['available'] and CUTS[-1] in p['available']:
            impacts = []
            for t in (CUTS[0], CUTS[-1]):
                g = p['introductions'][str(t)]
                impacts.append(_subtract(_presence(g['edited']), _presence(g['parent'])))
            rows.append(_subtract(*impacts))
    return _estimate(rows)


def _levels(pairs):
    """Compare absolute levels on exactly the primary denominator."""
    first, last = str(CUTS[0]), str(CUTS[-1])
    matched = [(p['introductions'][first], p['introductions'][last]) for p in pairs
               if CUTS[0] in p['available'] and CUTS[-1] in p['available']]
    occupied = [(a, b) for a, b in matched if a['resident'] and b['resident']]
    return dict(early_minus_late_edited=_compare((a['edited'], b['edited']) for a, b in matched),
                early_minus_late_parent=_compare((a['parent'], b['parent']) for a, b in matched),
                occupied_both_edited=_compare((a['edited'], b['edited']) for a, b in occupied))


def _placement(pairs, recorded=False):
    """The one recorded suffix has varying follow-up. Never pool it with fixed futures."""
    def group(arm):
        if not recorded:
            return arm['fresh']
        return {key: [outcome] for key, outcome in arm['recorded_stream'].items()}

    actual = [group(p['placements']['actual']) for p in pairs]
    movable = [p['placements'] for p in pairs if 'alternate' in p['placements']]
    alternate = [group(arms['alternate']) for arms in movable]
    matched = [group(arms['actual']) for arms in movable]
    return dict(actual=_arms(actual), alternate=_arms(alternate),
                alternate_minus_actual_edited=_compare(
                    (b['edited'], a['edited']) for a, b in zip(matched, alternate, strict=True)))


def _loss(pairs):
    lost = [p for p in pairs if not p['gain']['terminal'][1]]
    gone = [p for p in lost if not p['gain']['terminal'][0]]
    same = [p for p in pairs if not p['gain']['survived_placement']]
    return dict(lost_continuous=len(lost), lost_family=len(gone),
                removed_at_birth=len(same),
                removed_at_birth_donors=[p['donor'] for p in same],
                unavailable_alternate=sum('alternate' not in p['placements'] for p in pairs),
                removed_at_alternate=sum(p['gain']['survived_alternate'] is False for p in pairs),
                recorded_stream=_placement(pairs, True), fresh=_placement(pairs),
                given_lost_family=dict(recorded_stream=_placement(gone, True),
                                       fresh=_placement(gone)),
                given_lost_continuous=dict(recorded_stream=_placement(lost, True),
                                           fresh=_placement(lost)),
                given_removed_at_birth=dict(recorded_stream=_placement(same, True),
                                            fresh=_placement(same)))


def summarize(pairs, panel, details):
    gains = [p for p in pairs if p['gain']]
    later = [p['gain']['after_512'] for p in gains if p['gain']['after_512'] is not None]
    terminal = [p['gain']['terminal'] for p in gains]
    result = dict(status='COMPLETE', panel=panel, sources=INPUTS, pairs_sha256=digest(pairs),
                  design=dict(follow=FOLLOW, repeats=REPEATS, cuts=list(CUTS),
                              endpoint='any living kin including entrant',
                              primary='early minus late, edited minus parent, independent recipient',
                              evidence='exploratory D2 four-row slow-change replay'),
                  assigned=len(pairs), census_rows_checked=6*len(pairs), gains=len(gains),
                  no_gain=len(pairs)-len(gains), censored_512=len(gains)-len(later),
                  block_distinguishable=sum(p['gain']['shortest_block_difference'] is not None
                                            for p in gains),
                  historical_family_512=sum(_presence(later)),
                  historical_continuous_512=sum(_presence(later, 1)),
                  historical_family_terminal=sum(_presence(terminal)),
                  historical_continuous_terminal=sum(_presence(terminal, 1)),
                  primary=_primary(gains), matched_levels=_levels(gains),
                  without_7000984=_primary([p for p in gains if p['donor'] != CASE]),
                  independent={str(t): _introduction(gains, t) for t in CUTS},
                  placement=_loss(gains))
    if panel is None:
        p = pairs[0]
        result.update(donor=p['donor'], recipient=p['recipient'], gain=p['gain'])
    if details:
        result['endpoint_fields'] = ['family', 'continuous_tracker', 'entrant_alive']
        result['pairs'] = pairs
    return result
