"""Cross-check published aggregates. Individual studies provide the full replay."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GPU = ROOT.parents[2] / 'experience/erg_memory/d2'


def read(name, file='results.json'):
    return json.loads((ROOT / name / file).read_text())


def rows(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def require(ok, label):
    if not ok:
        raise ValueError(f'inconsistent D2 evidence in {label}')


def archive():
    v, n, p, a = map(read, ('value', 'native', 'path', 'magnitude'))
    source = v['rows']['switch']['all']
    r = source['total']
    native = n['larger']['totals']['opposite_private']
    require(v['exposed'] == n['larger']['exposed'] == r['individuals'], 'exposed archive')
    require(native['factual_cue_changed'] == r['changed'] == r['better'] + r['worse'] + r['neutral'],
            'state substitutions')
    require(native['preference_reversals'] == native['mixed_difference'] == 0, 'cue order')
    require(p['members'] == a['members'] == sum(x['eligible'] for x in p['assignments'].values()),
            'roster')
    raw = {}
    for family, group in a['conditions'].items():
        screen = group['screen']
        raw[family] = screen['raw_joint']['members']
        require(raw[family] == screen['affine_impossible']['members']
                and screen['sign_joint']['members'] == 0, 'opposing answers')
    eco = read('ecology')
    observed = eco['observed']
    active = eco['stages']['action']
    require(observed['latest'] - observed['latest_no_probe_hit'] == active['latest']
            and observed['harm'] - observed['harm_no_probe_hit'] == active['harm'],
            'D4 history overlap')
    overlap = [observed['subjects'], observed['latest'], active['latest'], observed['harm']]
    return dict(exposed=v['exposed'], members=p['members'], distinguishable=raw, ecology=overlap,
                windows=[source[f'window{i}']['net_hits'] for i in (1, 2)],
                **{k: r[k] for k in ('contexts', 'people_changed', 'changed', 'better', 'worse', 'neutral')})


def pause():
    arms = [x['arms'] for x in read('interrupt')['gaps'].values()]
    result = {}
    for name in ('full', 'one_step', 'reset', 'sham'):
        result[name] = {field: sum(row[name][field] for row in arms) for field in
                        ('post_correct', 'post_reached', 'post_missed', 'net', 'correct1', 'correct2')}
    require(result['full'] == result['sham'] and result['reset'] == result['one_step'],
            'pause controls')
    result['switch_gains'] = [[g['full'][f'correct{i}'] - g['one_step'][f'correct{i}']
                              for i in (1, 2)] for g in arms]
    return result


def noise():
    observed = {}
    for row in rows('noisy/pairs.csv'):
        if (row['body'], row['tape'], row['arm']) == ('0', '-1', 'k1'):
            observed[row['noise']] = {k: int(row[k]) for k in ('net', 'pairs', 'first5', 'last5')}
    expected = {}
    for law, arms in read('clusters').items():
        require(arms['k1']['den'] == arms['k2']['den'], 'common noise weights')
        if law in ('paired', 'four_pairs'):
            require(arms['k1']['probes'] == arms['k1']['followed'] > 0, 'paired sign')
        expected[law] = [row['net'] / row['den'] for row in (arms['k1'], arms['k2'])]
    tables = read('confidence', 'selected.json')
    oracle = read('oracle')
    require(oracle['tables'] == tables and tables['k2'] == [-1, 2, 1, 2], 'frozen machines')
    hazards = {key: dict(optimum=group['combined'],
                         net=[float(group['machines'][k]['net'][0]) for k in tables])
               for key, group in oracle['hazards'].items()}
    grid = {}
    for age, laws in read('confidence')['tests'].items():
        grid[age] = {}
        for rate, entries in laws.items():
            require(entries['k1'] == entries['collapse2'] == entries['binary'], 'strength collapse')
            grid[age][rate] = [[entries[k]['net'], entries[k]['accuracy'],
                                *entries[k]['first_after_switch']] for k in tables]
    return dict(realized=observed, expectation=expected, hazard=hazards, grid=grid)


def sampling():
    histories = read('sampling')['witnesses']['raw']
    pairs = {(r['regime'], r['arm']): int(r['net_delta']) for r in rows('sampling/pairs.csv')
             if r['body'] == '0'}
    recap = {}
    for comparator in ('no_bit', 'one_step', 'reset', 'sham'):
        stable, slow, fast, equal, raw = (pairs[r, comparator] for r in
                                         ('stationary', 'slow', 'fast', 'equal', 'raw'))
        require(raw == stable + slow + fast and equal == raw + 7 * stable, 'regime weights')
        recap[comparator] = [raw, equal]
    mixture = {key: [row[k]['expected'] for k in ('full', 'one_step', 'age_start', 'no_bit')]
               for key, row in read('horizon')['estimates'].items()
               if key == '96' or key.startswith('stationary_')}
    return dict(witnesses=histories, totals=recap, mix=mixture)


def access():
    return {r['neutral_acceptance']: float(r['target']) for r in rows('duplicate/probabilities.csv')
            if (r['price'], r['phase_length'], r['proposals']) == ('free', '32', '192')}


def population(path):
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    require(not d['missing'] and d['usage']['panels'] == 18 and len(d['main']) == 4, 'completed ERG')
    assign = sum(g['assigned'] for g in d['main'].values())
    require(assign == d['total']['assigned'] == 8192, 'distinct origins')
    groups = []
    for key in ('B', 'C', 'F'):
        cells = [d['main'][f'{i}_{i+2048}']['modes'][key] for i in range(0, 8192, 2048)]
        total = d['total']['modes'][key]
        for field in ('ticks', 'ordinary', 'substituted', 'failed_both'):
            require(sum(r[field] for r in cells) == total[field], 'disjoint ' + field)
        groups.append(dict(quarters=[r['ticks'] / 2048 for r in cells], mean=total['ticks'] / assign,
                           ordinary=total['ordinary'], substituted=total['substituted']))
    result = dict(usage=d['usage'], modes=groups, predictions=[d['prediction_one'], d['prediction_two']])
    extra = path.parent / 'pilot/supplement.json'
    if extra.is_file():
        sup = json.loads(extra.read_text())
        small, rest = sup['pilot'], sup['remainder']
        old = d['breakdown']['0_792']['modes']['F']
        require(small['ticks'] + rest['ticks'] == old['ticks']
                and small['ticks'] == sup['old_ticks'] - sup['new_ticks']
                and small['joint_failure_ticks_bounds'] == [small['ticks']]*2
                and sup['usage']['assignments'] == 228, 'pilot work')
        result['pilot'] = dict(ticks=small['ticks'], remaining=rest['ticks'],
                               lower=rest['joint_failure_ticks_bounds'][0], usage=sup['usage'])
    return result


def report():
    return dict(archive=archive(), pause=pause(), noise=noise(), sampling=sampling(),
                duplicate=access(), gpu=population(GPU / 'results.json'))
