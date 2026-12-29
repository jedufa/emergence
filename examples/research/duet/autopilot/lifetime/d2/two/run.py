"""Read the D4 archive. No dispatch, source changes or simulator calls."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEDULES = ('grouped', 'interleaved')
ENDPOINTS = ('living', 'alive')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows, columns):
    out = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        check(key not in out, f'duplicate {key}')
        out[key] = row
    return out


def signs(values):
    values = list(values)
    return [sum(x > 0 for x in values), values.count(0), sum(x < 0 for x in values)]


def occupancy(pairs):
    """Report intact only, two only, both, neither. Counts refer to placements."""
    flags = [(a > 0, b > 0) for a, b in pairs]
    return [flags.count(p) for p in [(True, False), (False, True), (True, True), (False, False)]]


def paired(rows, keys, mode, first, second):
    table = index(rows, (*keys, mode))
    return {k: (table[k+(first,)], table[k+(second,)]) for k in {v[:-1] for v in table}}


def communities(groups):
    # The same population appears in two structural screens. Verify the
    # archived frame hashes and resident counts before merging.
    unique = {}
    for records in groups:
        for key, pair in records.items():
            value = tuple((int(r['active']), r['sha256'], r['prior']) for r in pair)
            check(unique.setdefault(key, value) == value, 'different trajectories in overlap')
    return {k: (a[0], b[0]) for k, (a, b) in unique.items()}


def expansion(read):
    groups = range(1, 5)
    worlds = {}
    screens = {}
    for g in groups:
        root = f'expansion/g{g}'
        rows = [r for r in read(root+'/worlds/results.csv') if r['arm']=='rotating_scattered']
        check(len(rows)==512, 'expansion block')
        for r in rows:
            seed = r['seed']
            check(seed not in worlds, 'repeated founder')
            worlds[seed] = g, int(r['entry_active']), int(r['active'])
        for screen in ('narrow','wide'):
            records = read(root+'/interventions/'+screen+'-cases.csv')
            cases = paired(records, ('seed','shift'), 'trial', 'replay', 'two')
            for (s, p), (a, b) in cases.items():
                group, entry, active = worlds[s]
                check(group==g and entry and p in ('0','1') and
                      (s,'1' if p=='0' else '0') in cases, 'case membership')
                if p=='0':
                    check(int(a['active'])==active, 'actual endpoint')
            screens[g, screen] = cases
    paired_cases = communities(screens.values())
    check(len(paired_cases)==86 and sum(map(len,screens.values()))==152, 'coverage')
    original = {s for s, (_, _, active) in worlds.items() if active}
    enrolled = {s for s, _ in paired_cases}
    check(original <= enrolled, 'missing survivor')
    report = dict(assigned=len(worlds), entrants=sum(e>0 for _,e,_ in worlds.values()),
                  original_survivors=len(original), tested=len(enrolled),
                  raw_placements=sum(map(len,screens.values())),
                  all=occupancy(paired_cases.values()))
    for label, selection in [('survivors',original), ('others',enrolled-original)]:
        report[label] = {p:occupancy(paired_cases[s,p] for s in selection) for p in ('0','1')}
    entrants = {s:active for s,(g,entry,active) in worlds.items() if g>=3 and entry}
    return report, entrants


def summarize(rows, baseline):
    by_key = index(rows, ('seed','map','schedule','mode'))
    seeds = set(baseline)
    modes = ('intact','latest','two','silent','opposite')
    check(set(by_key)==set(itertools.product(seeds,('0','1'),SCHEDULES,modes)), 'incomplete panel')
    for s, m, c in itertools.product(seeds, ('0','1'), SCHEDULES):
        a = by_key[s,m,c,'intact']
        for arm in modes:
            b = by_key[s,m,c,arm]
            check(int(b['trials'])==64 and a['hazards']==b['hazards'] and
                  a['equal_adjacent']==b['equal_adjacent'], 'map mismatch')
            check(int(a['alive'])-int(b['alive'])==int(b['alive_up'])-int(b['alive_down']),
                  'paired survival')
            for e in ENDPOINTS:
                check(int(b[e+'_up'])+int(b[e+'_down'])<=int(b['diverged'])<=64,
                      'pair counts')
    def delta(s, c, e, arm='two', maps='01'):
        return sum(int(by_key[s,m,c,'intact'][e])-int(by_key[s,m,c,arm][e]) for m in maps)
    def both_maps(s,c,e):
        return all(delta(s,c,e,maps=m)>0 for m in '01')
    out = dict(entrants=len(seeds), origins_alive=sum(x>0 for x in baseline.values()))
    for c in SCHEDULES:
        def total(metric):
            return sum(int(by_key[s,m,c,'two'][metric]) for s in seeds for m in '01')
        report = {}
        for e in ENDPOINTS:
            diffs = {s:delta(s,c,e) for s in seeds}
            net = sum(diffs.values())
            plus = {s for s in seeds if delta(s,c,e,'latest')>0}
            report[e] = dict(signs=signs(diffs.values()), net=net,
                             non_survivors=signs(diffs[s] for s in seeds if not baseline[s]),
                             non_survivor_net=sum(diffs[s] for s in seeds if not baseline[s]),
                             leave_one_out=[net-max(diffs.values()),net-min(diffs.values())],
                             among_latest_wins=signs(diffs[s] for s in plus),
                             wins_both_maps=sum(both_maps(s,c,e) for s in seeds),
                             losses_both_maps=sum(all(delta(s,c,e,maps=m)<0 for m in '01') for s in seeds),
                             copy_wins_losses=[total(e+'_up'),total(e+'_down')])
        report['diverged'] = total('diverged')
        report['both_endpoints_both_maps'] = sum(all(both_maps(s,c,e) for e in ENDPOINTS) for s in seeds)
        out[c] = report
    def sweeps(s, arm):
        return all(delta(s,c,e,arm,m)>0 for c in SCHEDULES for e in ENDPOINTS for m in '01')
    winners = sorted(s for s in seeds if sweeps(s,'two'))
    out['both_schedules_maps_endpoints'] = winners
    out['original_survivors_among_them'] = [s for s in winners if baseline[s]]
    # Post hoc comparison. The four winners were known before this addition.
    out['also_beat_latest'] = [s for s in winners if sweeps(s,'latest')]
    out['also_beat_silent'] = [s for s in winners if sweeps(s,'silent')]
    out['also_beat_opposite'] = [s for s in winners if sweeps(s,'opposite')]
    out['minimum_differences'] = {
        s:{arm:[min(delta(s,c,e,arm,m) for c in SCHEDULES for m in '01')
                for e in ('alive','living')] for arm in modes[1:]} for s in winners
    }
    return out


def other(read):
    out = {}
    for label, files in [('discovery',['discovery/feedback/feedback','discovery/wide/cases']),
                         ('replication',['replication/contrast/cases','replication/wide/cases']),
                         ('pilot',['pilot/feedback/feedback'])]:
        items = [paired(read(f+'.csv'),('seed','shift'),'trial','replay','two') for f in files]
        out[label] = occupancy(communities(items).values())
    for name,file,keys,mode,second in [
        ('residual','residual/readouts',('seed','offset'),'trial','two'),
        ('alternating_rows','alternation/copies',('seed','offset'),'trial','last_2'),
        ('exceptional','exceptional/copies',('rate','shift'),'arm','two')]:
        cases = paired(read(file+'.csv'), keys, mode, 'intact', second)
        out[name] = occupancy((int(a['active']),int(b['active'])) for a,b in cases.values())
    for name, keys, energy in [('predictability',('schedule','seed','map'),'living'),
                               ('portability',('rate','seed'),'living_energy'),
                               ('held_loop',('rate','map'),'living_energy'),
                               ('isolated_loop',('rate','map'),'living_energy')]:
        pairs = paired(read(name+'/populations.csv'),keys,'mode','intact','two')
        for x in sorted({k[0] for k in pairs}):
            entries = [p for k,p in pairs.items() if k[0]==x]
            out[name+'_'+x] = [sum(int(a['trials']) for a,b in entries)]
            for e in ('alive',energy):
                out[name+'_'+x].append(sum(int(a[e])-int(b[e]) for a,b in entries))
    return out


def study(root):
    sources = {}
    def read(rel):
        raw = (root/rel).read_bytes()
        sources[rel] = hashlib.sha256(raw).hexdigest()
        return list(csv.DictReader(raw.decode().splitlines()))
    worlds, entrants = expansion(read)
    rows = []
    for i in range(9,17):
        cohort = f'b{i:02}'
        block = read('second_panel/'+cohort+'/populations.csv')
        check(all(r['cohort']==cohort for r in block), 'wrong block')
        rows.extend(block)
    check(len(entrants)==161, 'second panel membership')
    return dict(expansion=worlds, isolated=summarize(rows,entrants), separate=other(read),
                sources=sources)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='D4 data directory at 5fbb4b2')
    args = parser.parse_args()
    result = study(args.data)
    check(result==json.loads((HERE/'results.json').read_text()), 'recount differs from archive')
    print(json.dumps(result, indent=2, sort_keys=True))
