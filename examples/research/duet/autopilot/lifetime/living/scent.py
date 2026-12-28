"""Exploratory readout added after registration. No intervention enters a live world."""
from .native import check, e, STOCKS

OUTCOMES = ('rest_gather', 'gather_rest', 'rest_rest', 'gather_gather', 'one_other', 'both_other')
FLIPS = OUTCOMES[:2]


def outcome(scores, weights, feature):
    """Winners at feature 8 equal to -16 and +16, keeping all other inputs fixed."""
    def action(value):
        adjusted = [s+(value-feature)*w for s, w in zip(scores, weights, strict=True)]
        return adjusted.index(max(adjusted))

    low, high = action(-16), action(16)
    if low not in (0, 5) or high not in (0, 5):
        return 'both_other' if low not in (0, 5) and high not in (0, 5) else 'one_other'
    return ('rest' if not low else 'gather')+'_'+('rest' if not high else 'gather')


def diagnose(person, row, trace):
    """Each classified choice is nested in an individual, arm, stock and polarity."""
    counts = dict.fromkeys(OUTCOMES, 0)
    first, second = 0, 0
    if person is not None:
        weights = person['policy'][8::16]
        check(len(weights) == 7, 'scent weights')
        a, b, _, _ = e.schedule(row['seed'])
        for t, d in enumerate(trace):
            name = outcome(d['scores'], weights, d['features'][8])
            counts[name] += 1
            if row['arm'] != 'neutral' and name != 'both_other':
                check(d['cue_flip'] == (name in (*FLIPS, 'one_other')), 'observed sign swap')
            if name in FLIPS:
                check((weights[5] > weights[0] if name == 'rest_gather' else weights[5] < weights[0]),
                      'flip conflicts with gather-minus-rest slope')
                first += a <= t < a+16
                second += a+b <= t < a+b+16
    check(sum(counts.values()) == row['ticks'], 'scent accounting')
    return dict(counts, flip1=first, flip2=second)


def summarize(rows):
    results = []
    for stock in STOCKS:
        for arm in e.ARMS:
            records = [r for r in rows if r['stock'] == stock and r['arm'] == arm]
            totals = {k: sum(r['scent_'+k] for r in records) for k in (*OUTCOMES, 'flip1', 'flip2')}
            flips = [r['seed'] for r in records if r['scent_rest_gather'] or r['scent_gather_rest']]
            results.append(dict(stock=stock, arm=arm,
                                comparison='two_hypothetical_signs' if arm == 'neutral' else 'observed_sign_swap',
                                choices=sum(totals[k] for k in OUTCOMES), **totals,
                                flips=totals['rest_gather']+totals['gather_rest'],
                                copies_with_flip=len(flips), uids_with_flip=len(set(flips))))
    return results
