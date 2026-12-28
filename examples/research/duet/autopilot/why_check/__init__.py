"""Read-only, standard-library audit of a completed causal birth pilot.

The checker derives the expected experiment tree from the founder block, raw
survey outcomes and intact traces. Report rows never determine the core arm
set, whether a follow-up is due, or survival in any arm.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

from . import relays
from .records import count, encode, expect, read, same, sha, survey, unpack, windows
from .screen import nominations, select

SCREEN = ('sham','cancel','reserve','extra')
FACTORIAL = SCREEN + ('escrow','refund')
PROBES = ('pay_a','pay_b','refund_a','refund_b','no_mating','no_mating_a','no_mating_b','rest')
SUSTAINED = ('no_mating','rest','no_mating_a','no_mating_b')


def _coverage(directory, expected, optional=()):
    expect(directory.is_dir() and not directory.is_symlink(), f'invalid directory {directory}')
    entries = list(directory.iterdir())
    actual = {p.name for p in entries} - set(optional)
    expect(not any(p.is_symlink() for p in entries) and actual == set(expected),
           f'incomplete or unexpected measurements in {directory.name}')


def _ordered_probes(ends, event):
    """Derive the two optional repeats, preserving ties in the registered order."""
    singles = []
    for op in SUSTAINED:
        keys = [k for k in ends if k.startswith(op+'_at_')]
        expect(len(keys) <= 1, 'duplicated one-tick intervention')
        for key in keys:
            tick = key[len(op+'_at_'):]
            expect(re.fullmatch('[1-9][0-9]{0,4}',tick) and event['tick'] < int(tick) <= 14400
                   and not ends[op], 'invalid one-tick intervention')
            if not ends[key]:
                singles.append(key)
    sustained = [role for role in SUSTAINED if not ends[role]]
    balances = [role for ref,pair in [('sham',('refund_a','refund_b')),
                                      ('escrow',('pay_a','pay_b'))]
                for role in pair if bool(ends[role]) != bool(ends[ref])]
    return (singles+sustained+balances)[:2]


def _dates(sham):
    """Derive candidate single-tick requests before inspecting the treatment results."""
    event = sham['target']
    first = {}
    for role,member in [('no_mating','child'),('no_mating_a','a'),('no_mating_b','b')]:
        mating = sham['family'][member]['first_mating']
        if mating is not None:
            first[role] = mating['tick']
    actions = [r['tick'] for r in sham['local'] if r['uid']==event['uid']
               and r['tick']>event['tick'] and r['action']>0]
    if actions:
        first['rest'] = min(actions)
    return first


def _receipt(r, role, event):
    # Reconstruct each cell from child presence and the two independent charges.
    role,sensor,_,_ = relays.decode(role)
    kept = role not in ('cancel','reserve','escrow','pay_a','pay_b')
    expected = dict(hit=1, committed=int(kept),
                    next_id=event['uid'] + 1 + (role=='extra') - (role=='cancel'))
    for parent in ('a','b'):
        paid = (role not in ('refund','refund_'+parent) if kept
                else role in ('escrow','pay_'+parent))
        after = event['energy_'+parent] - 15*paid
        expected['paid_'+parent] = 15*paid
        expected['after_'+parent] = expected['sensor_'+parent] = after
        if sensor == parent:
            expected['sensor_'+parent] = event['energy_'+parent] - 15*(not paid)
    expected['external'] = 30*kept - expected['paid_a'] - expected['paid_b']
    same({k:r[k] for k in expected}, expected, 'wrong ID, parental charge or external balance')
    forced = count(r['forced'])
    count(r['changed'],forced)
    expect(role.split('_at_')[0] == 'rest' or not forced, 'unrequested action override')
    expect('_at_' not in role or forced <= 1, 'action override exceeded one tick')


def _measure(record, base, trace, event, role, suffix, at_event):
    same([record[k] for k in ('op','target','suffix')], [role,event,suffix],
         'operation, birth or suffix changed')
    _receipt(record['receipt'], role, event)
    branch = record['branch']
    ticks, decisions, end = windows(base['start'], branch)
    t = event['tick']
    frames = record['frames']
    expect(ticks >= t and len(frames) == min(ticks,t+96)+1, 'incomplete event frames')
    expect(frames[:t] == trace['frames'][:t], 'pre-event census changed')
    for i in range(t,len(frames)):
        f = frames[i]
        previous = frames[i-1]['living']
        births, deaths = count(f['births']), count(f['deaths'],previous)
        expect(f['tick'] == i and count(f['living'],512) == previous+births-deaths and
               2*births <= previous-deaths and f['energy'] >= 59*count(f['rich'],f['living'])+f['living'],
               'inconsistent post-event census')
    if ticks < len(frames):
        expect(frames[ticks]['living'] == end, 'terminal census mismatch')
    if suffix is None:
        at_event[role] = frames[t]
        if role == 'sham':
            same(branch, base['branches'][0], 'sham differs from survey')
            m = min(len(frames), len(trace['frames']))
            expect(frames[:m] == trace['frames'][:m], 'sham differs from trace')
    else:
        same(frames[t], at_event[role], 'suffix affected the event tick')
    return ticks, decisions, end


def _controls(record, controls, checks):
    """Negative controls share the sham for their own suffix, never a different context."""
    role,suffix = record['op'],record['suffix']
    if role == 'sham':
        controls[suffix] = sha(encode(record['branch']))
    elif role.split('_at_')[0] == 'rest' and not record['receipt']['changed']:
        expect(sha(encode(record['branch'])) == controls[suffix], 'inert action altered outcome')
        checks['inert_action_controls'] += 1
    event = record['target']
    family = record['family']
    for key in ('a','b','child'):
        subject = family[key]
        present = key != 'child' or bool(record['receipt']['committed'])
        uid = event['uid' if key == 'child' else key]
        same([subject['uid'],subject['present']], [uid,present], 'wrong family member')
        expect(not subject['survived'] or (present and int(record['branch']['rows'][-1]['active'])),
               'impossible family survivor')
    barred = {'no_mating':'child','no_mating_a':'a','no_mating_b':'b'}.get(role)
    if barred:
        subject = family[barred]
        expect(subject['offspring_count'] == 0 and subject['first_mating'] is None,
               'barred subject reproduced')
        checks['mating_exclusions'] += 1


def _pattern(ends, roles):
    return tuple(bool(ends[op]) for op in roles)


def _interpretation(ends, hit):
    """Reconstruct every one-variable comparison from an independent list of pairs."""
    if not hit:
        return 'No endpoint flip',[]
    if not ends['extra'] or bool(ends['cancel']) != bool(ends['reserve']):
        label = 'Numbering sensitive'
    else:
        labels = {(False,False):'Joint dependence', (True,False):'Parent payments',
                  (False,True):'Child presence', (True,True):'Alternative routes'}
        label = labels[_pattern(ends,('escrow','refund'))]
    interventions = {
        'child presence': [('reserve','refund'),('escrow','sham'),('pay_a','refund_b'),('pay_b','refund_a')],
        'A paying': [('reserve','pay_a'),('pay_b','escrow'),('refund','refund_b'),('refund_a','sham')],
        'B paying': [('reserve','pay_b'),('pay_a','escrow'),('refund','refund_a'),('refund_b','sham')],
    }
    pairs = [dict(factor=factor,off=x,on=y,end_off=ends[x],end_on=ends[y],
                  effect=int(bool(ends[y]))-int(bool(ends[x])))
             for factor,edges in interventions.items() for x,y in edges]
    return label,pairs


def _inspect_case(folder, base, trace, event, case, suffixes, totals, checks, by_op):
    """Reconstruct screening first and conditionally require all extensions."""
    same(case['event'], event, 'wrong selected birth')
    if 'ref' in case:
        expect(case['ref'] == f"origins/{case['seed']}/{case['group']}/0/sham.z", 'case reference')
    at_event = {}
    controls = {}
    dates = {}
    families = {}
    frames_by_cell = {}

    def measure(roles, suffix=None):
        context = folder/str(suffix or 0)
        ends = {}
        for role in roles:
            record,_ = unpack(context/f'{role}.z')
            t,d,n = _measure(record,base,trace,event,role,suffix,at_event)
            _controls(record,controls,checks)
            relays.verify_arm(record,frames_by_cell)
            if role in relays.BASES and suffix is None:
                families[role] = record['family']
            if role == 'sham' and suffix is None:
                dates.update(_dates(record))
            ends[role] = n
            totals.update(followups=1, ticks=t, decisions=d)
            by_op[role] += 1
        return ends

    ends = measure(SCREEN)
    sham,cancel,reserve,extra = _pattern(ends,SCREEN)
    hit = len({sham,cancel,reserve,extra}) > 1
    stable = sham and extra and not cancel and not reserve
    same([case['hit'],case['stable']], [hit,stable], 'screen decision')
    totals.update(screened=1, hits=int(hit))
    checks.update(stable=int(stable), null_screens=int(not hit), id_only_changes=int(sham != extra),
                  cancellation_id_changes=int(cancel != reserve),
                  zero_copy=int(event['copies'] == 0), zero_pedigree=int(event['pedigree'] == 0),
                  pedigree_controls=int(case['group']=='pedigree'),
                  pedigree_control_hits=int(hit and case['group']=='pedigree'))
    if hit:
        ends.update(measure(('escrow','refund',*PROBES)))
        singles = [f'{role}_at_{dates[role]}' for role in SUSTAINED if role in dates and not ends[role]
                   and event['tick'] < dates[role] <= 14400]
        ends.update(measure(singles))
        checks.update(one_tick=len(singles), one_tick_losses=sum(not ends[k] for k in singles))
        checks.update(factorials=1, escrow_changes=int(sham != bool(ends['escrow'])),
                      refund_changes=int(reserve != bool(ends['refund'])))
    probes = _ordered_probes(ends,event) if hit else []
    relay = relays.plan(ends,families if hit else {},event['tick'])
    if hit:
        ends.update(measure(relays.requests(relay)))
        relay['repeat'] = relays.extension(relay,ends,{*FACTORIAL,*probes})
        checks.update(sensor_swaps=2*len(relay['sensors']), adjacent_controls=len(relay['matings']),
                      relay_extensions=int(bool(relay['repeat'])))
    same(case['relays'],relay,'sensor or mating allocation')
    same(case['ends'],ends,'original endpoints')
    label, pairs = _interpretation(ends,hit)
    same(case['classification'],label,'primary interpretation')
    same(sorted(case['contrasts'],key=encode),sorted(pairs,key=encode),'single-factor comparisons')
    _coverage(folder/'0', (op+'.z' for op in ends))
    fields = suffixes if hit else []
    _coverage(folder, ['0', *map(str,fields)])
    same(case.get('probes',[]),probes,'secondary probe allocation')
    repeats = []
    for field in fields:
        roles = (*FACTORIAL,*probes,*relay['repeat'])
        frames_by_cell.clear()
        _coverage(folder/str(field), (op+'.z' for op in roles))
        r = measure(roles, field)
        match = _pattern(r,FACTORIAL) == _pattern(ends,FACTORIAL)
        repeats.append(dict(field=field, ends=r, match=match))
        checks.update(suffixes=1, suffix_matches=int(match),
                      suffix_failed_sham=int(not r['sham']),
                      suffix_id_only_changes=int(bool(r['sham']) != bool(r['extra'])),
                      suffix_cancellation_id_changes=int(bool(r['cancel']) != bool(r['reserve'])))
    same(case['repeats'],repeats,'suffix fields, endpoints or matches')


def _check(root):
    plan = read(root/'plan.json')
    report = read(root/'report.json')
    historical = plan['historical']
    expect(type(historical) is bool, 'invalid historical flag')
    label = 'Historical regression' if historical else 'Fresh worlds'
    same([report[k] for k in ('version','historical','label')], [1,historical,label],
         'report provenance')
    first,n = plan['first'],plan['starts']
    index = count(plan['index'],999)
    fields = [3700000001 + 65537*(4*index+i) for i in range(4)]
    expect(fields[-1] < 2**32 and count(plan['limit'],256) > 0, 'invalid field or origin limit')
    census, survivors = survey(root/'survey', first, n)
    chosen = select(survivors, plan['limit'])
    if (root/'allocation.json').exists():
        allocation = read(root/'allocation.json')
        # 1 trace and up to 4 events. Per event, 14 original arms, 4 dated
        # probes, 8 relay arms, then up to 10 arms in each of 4 contexts.
        bound = 1 + 4*(14+4+8+4*10)
        expected = dict(selected=chosen,reserved=bound*len(chosen),fields=fields,plan=plan,
                        survey=sha((root/'survey/origins.csv').read_bytes()))
        same({k:allocation[k] for k in expected},expected,'allocation contract')
    if chosen or (root/'origins').exists():
        _coverage(root/'origins',map(str,chosen))
    expect(not set(fields).intersection(2251000001+15013*i for i in range(first,first+n)),
           'reused original field')
    cases = {(c['seed'],c['group']):c for c in report['cases']}
    expect(len(cases) == len(report['cases']), 'duplicate report case')
    totals = Counter(starts=n, entrants=census['entrants'], survivors=len(survivors),
                     origins=len(chosen), logged=0, eligible=0, screened=0, hits=0, followups=0,
                     ticks=census['world_ticks'], decisions=census['agent_decisions'])
    checks = Counter(stable=0, null_screens=0, one_tick=0, one_tick_losses=0, id_only_changes=0,
                     sensor_swaps=0, adjacent_controls=0, relay_extensions=0,
                     inert_action_controls=0, mating_exclusions=0, pedigree_controls=0,
                     pedigree_control_hits=0,
                     cancellation_id_changes=0, zero_copy=0,
                     zero_pedigree=0, factorials=0, escrow_changes=0, refund_changes=0,
                     suffixes=0, suffix_matches=0, suffix_failed_sham=0,
                     suffix_id_only_changes=0, suffix_cancellation_id_changes=0)
    by_op = Counter(trace=len(chosen))
    for seed in chosen:
        folder = root/'origins'/str(seed)
        before = totals.copy()
        reviewed = []
        trace,_ = unpack(folder/'trace.z')
        base = survivors[seed]
        eligible, selected = nominations(base,trace)
        ticks,decisions,_ = windows(base['start'], trace['branch'])
        totals.update(logged=len(trace['births']),eligible=eligible,followups=1,
                      ticks=ticks,decisions=decisions)
        _coverage(folder,['trace.z',*selected],optional=('journal','casebook.json'))
        for group,event in selected.items():
            case = cases.pop((seed,group), None)
            expect(case is not None, f'missing decision {seed}/{group}')
            try:
                _inspect_case(folder/group,base,trace,event,case,fields,totals,checks,by_op)
            except ValueError as exc:
                raise ValueError(f'{seed}/{group}: {exc}') from exc
            reviewed.append(case)
        if (folder/'casebook.json').exists():
            spent = {k:totals[k]-before[k] for k in ('ticks','decisions','followups')}
            expected = dict(seed=seed,logged=len(trace['births']),eligible=eligible,
                            cases=reviewed,**spent)
            same(read(folder/'casebook.json'),expected, f'origin ledger {seed}')
    expect(not cases, 'case outside selected origins or events')
    same(report['summary'],dict(totals),'pilot summary or measured costs drift')
    expect(sum(by_op.values()) == totals['followups'], 'unaccounted execution')

    def priority(case):
        return (not case['stable'],not case['hit'],-sum(r['match'] for r in case['repeats']),
                bool(case['event']['pedigree']), case['seed'], case['event']['uid'])
    expect(report['cases'] == sorted(report['cases'],key=priority), 'case ranking drift')
    return dict(summary=dict(totals), survey=census, selected=chosen, checks=dict(checks),
                executions=dict(by_op))


def check(root):
    """Return independently measured totals. Raise ValueError on incomplete or inconsistent evidence."""
    try:
        return _check(Path(root))
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f'invalid or missing evidence: {exc}') from exc
