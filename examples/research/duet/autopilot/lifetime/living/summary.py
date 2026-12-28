"""Denominator checks and paired reductions of the living stock panel."""
from collections import Counter
from .native import STOCKS, check, e


def band(energy):
    if energy == '':
        return 'no_entry'
    return 'under48' if energy < 48 else ('48to95' if energy < 96 else '96plus')


def audit(r, subject):
    check((r['uid'], r['seed']) == (subject['uid'], subject['seed']), 'subject lookup')
    horizon, live = subject['horizon'], r['ticks']
    check(0 <= live <= horizon and (live == 0) == (subject['status'] == 'entry_loss'),
          'entry exposure')
    check(r['deaths'] in (0, 1) and (not live or live == horizon or r['deaths']), 'truncation')
    check(r['deaths'] == max(r['energy_deaths'], r['health_deaths']), 'death cause')
    check(r['rest']+r['moves']+r['gather']+r['attack'] == live and
          r['activity'] == live-r['rest'] and r['movement'] >= r['moves'], 'motor counts')
    check(r['net'] == r['earned']-r['lost']-r['upkeep']-r['activity']-r['movement'], 'ledger')
    if live:
        check(r['earned']+r['lost'] == subject['uptake']*r['gather'] and
              r['energy_deaths'] == (subject['energy']+r['net'] <= 0), 'harvest or energy death')
    for i, t in enumerate((0, subject['first'], subject['second'])):
        n = r[f'live{i}']
        g, a = r[f'gather{i}'], r[f'rest{i}']
        feedback = r[f'positive{i}']+r[f'negative{i}']
        check(n == min(16, max(0, live-t)) and g+a <= n and
              0 <= r[f'correct{i}'] <= min(8, g)+min(8, a) and
              0 <= g-feedback <= r['deaths'], 'window counts')
    if r['split_tick'] != '':
        check(r['stock'] != 'abundant' and 0 <= r['split_tick'] < live and
              r['reference_action'] != r['stock_action'], 'stock divergence')
    else:
        check(r['reference_action'] == r['stock_action'] == '', 'missing divergence')
    if r['arm'] in ('switch', 'sham'):
        check(r['arm_split'] == '', 'sham mismatch')


def flags(row, subj):
    full = row['ticks'] == subj['horizon']
    gather = all(row[f'gather{i}'] > 0 for i in (1, 2))
    both = gather and all(row[f'rest{i}'] > 0 for i in (1, 2))
    updated = all(row[f'positive{i}']+row[f'negative{i}'] > 0 for i in (1, 2))
    signs = all(min(row[f'positive{i}'], row[f'negative{i}']) > 0 for i in (1, 2))
    return dict(complete=full, alive_at_end=full and not row['deaths'],
                complete_without_harvest=full and not row['gather'],
                complete_harvest=full and gather, complete_feedback=full and updated,
                complete_both=full and both, complete_both_feedback=full and both and updated,
                complete_both_signs=full and both and signs)


def reduce_group(scope, rows, subjects):
    stock, arm = rows[0]['stock'], rows[0]['arm']
    out = dict(scope=scope, stock=stock, arm=arm, copies=len(rows), scheduled_per_window=16*len(rows),
               scheduled_ticks=sum(subjects[r['seed']]['horizon'] for r in rows),
               entry_losses=sum(not r['ticks'] for r in rows),
               stock_splits=sum(r['split_tick'] != '' for r in rows),
               arm_splits=sum(r['arm_split'] != '' for r in rows))
    for k in ('ticks', 'deaths', 'energy_deaths', 'health_deaths', 'earned', 'lost', 'upkeep',
              'activity', 'movement', 'net', 'cue_flips', 'rest', 'gather', 'moves', 'attack'):
        out[k] = sum(r[k] for r in rows)
    copies = [(r['seed'], flags(r, subjects[r['seed']])) for r in rows]
    for k in copies[0][1]:
        out[k] = sum(f[k] for _, f in copies)
    for k in ('complete', 'complete_both', 'complete_both_feedback', 'complete_both_signs'):
        by_uid = Counter(seed for seed, f in copies if f[k])
        out[k+'_uids'] = len(by_uid)
        out[k+'_both_polarities'] = sum(n == 2 for n in by_uid.values())
    for i in range(3):
        for name in ('live', 'correct', 'gather', 'rest', 'positive', 'negative'):
            out[name+str(i)] = sum(r[name+str(i)] for r in rows)
        out[f'both{i}'] = sum(min(r[f'gather{i}'], r[f'rest{i}']) > 0 for r in rows)
    return out


def paired(rows, baseline, subjects):
    out = dict(stock=rows[0]['stock'], copies=len(rows))
    changes = Counter()
    for r in rows:
        s = r['seed']
        left = flags(baseline[s, r['polarity']], subjects[s])
        right = flags(r, subjects[s])
        for k in left:
            cat = ('both' if left[k] else 'gain') if right[k] else ('loss' if left[k] else 'neither')
            changes[k, cat] += 1
    for k in left:
        for category in ('both', 'gain', 'loss', 'neither'):
            out[k+'_'+category] = changes[k, category]
    return out


def summarize(entrants, rows):
    subjects = {s['seed']: s for s in entrants if s['uid'] != ''}
    check(len(entrants) == 512 and len(subjects) == 128, 'origin denominator')
    groups = {(stock, arm): [] for stock in STOCKS for arm in e.ARMS}
    seen = set()
    for r in rows:
        key = (r['stock'], r['arm'], r['seed'], r['polarity'])
        check(key not in seen and r['polarity'] in (-1, 1), 'duplicate or invalid copy')
        seen.add(key)
        audit(r, subjects[r['seed']])
        groups[r['stock'], r['arm']].append(r)
    check(all(len(group) == 256 for group in groups.values()), 'missing copies')
    all_rows = [reduce_group('all', group, subjects) for group in groups.values()]
    base = {(r['seed'], r['polarity']): r for r in groups['abundant', 'switch']}
    pairs = []
    for stock in STOCKS:
        group = groups[stock, 'switch']
        for field in ('family', 'energy_band'):
            for value in sorted({s[field] for s in subjects.values()}):
                strata = [r for r in group if subjects[r['seed']][field] == value]
                all_rows.append(reduce_group(value, strata, subjects))
        if stock != 'abundant':
            pairs.append(paired(group, base, subjects))
    return all_rows, pairs
