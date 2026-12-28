"""Independent, read-only accounting across the local Duet mission's observers.

Only standard-library imports. There is deliberately no dependency on the
simulator, the coordinator, the selectors or the lab audit implementation.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import zlib

FOLDERS = dict(fields='panels', reference='panels', timing='timing',
               masks='masks', recovery='release', repeat='retry', births='births')
REPORTS = dict(fields='adaptive.json', reference='comparison.json')
PROGRAMS = {
    'memory': ('fields', 'masks', 'timing', 'recovery', 'repeat', 'births'),
    'timing': ('recovery', 'repeat', 'timing', 'fields'),
    'coverage': ('fields',), 'events': ('births', 'fields'), 'survey': (),
}
DURATIONS = (256, 320, 384, 448, 512)
ROLES = ('sham', 'cancel', 'reserve', 'extra')
EVENT_WINDOW = 3000
LOCKED_MODEL = Path(__file__).resolve().parents[1]/'release/A/rules.json'
MEASURES = ('executions', 'challenge_world_ticks', 'challenge_agent_decisions')


def _expect(flag, message):
    if not flag:
        raise ValueError(message)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _hash(obj):
    return sha256(_canonical(obj)).hexdigest()


def _load(path):
    return json.loads(path.read_bytes())


def _raw(path):
    codec = zlib.decompressobj()
    raw = codec.decompress(path.read_bytes())
    _expect(codec.eof and not codec.unused_data and not codec.unconsumed_tail,
            'invalid compressed record ' + path.name)
    parsed = json.loads(raw)
    _expect(_canonical(parsed) == raw, 'noncanonical record ' + path.name)
    return parsed


def _csv(path):
    with path.open(newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def _int(n, ceiling=None):
    _expect(type(n) is int and 0 <= n and (ceiling is None or n <= ceiling), 'invalid count')
    return n


def _kind(mode):
    _expect(mode in (0, 8), 'unsupported survey mode')
    return ('sustained',) if mode else ('intact',)


def _check_accounting(plan, inbox, reports, counts, reversals):
    """Check both actual charges and conservative preflight reservations."""
    spent = 0
    balance = _int(plan['extra_cap'])
    _expect(_hash(plan) == inbox['plan_sha256'], 'mission digest')
    stages = list(PROGRAMS[plan['objective']]) + (['reference'] if plan['reference'] else [])
    _expect([x['stage'] for x in inbox['decisions']] == stages, 'stage order or omission')
    n = len(counts.susceptible)
    cost = dict(fields=64 if len(counts.challenged) >= 16 else 0,
                masks=20*min(n,8), timing=11*min(n,8),
                recovery=21*min(n,16), repeat=32*min(reversals,3),
                births=29*min(len(counts.survivors),2), reference=192)
    if 'recovery' in stages:
        _expect(sha256(LOCKED_MODEL.read_bytes()).hexdigest() == plan['model'], 'fitted rule changed')
        if set(_load(LOCKED_MODEL)['origins']).intersection(counts.origins):
            cost['recovery'] = 0
    done = []
    measured = counts.by_stage
    for d in inbox['decisions']:
        stage = d['stage']
        if stage == 'reference' and 'fields' not in done:
            cost['reference'] = 0
        due = cost[stage]
        _expect(d['balance'] == balance and d['depends_on'] == done, 'receipt balance or dependency')
        _expect(d['reserve'] == due and (d['action'] == 'run') == (0 < due <= balance),
                'incorrect branch reservation or decision ' + stage)
        if d['action'] == 'skip':
            _expect(stage not in reports and stage not in measured and
                    not any(k in d for k in MEASURES), 'charged skipped stage')
            continue
        _expect(d['action'] == 'run' and stage in reports, 'unknown stage')
        _expect(_hash(reports[stage]) == d['report_digest'], 'report drift ' + stage)
        charged = [_int(d[k]) for k in MEASURES]
        _expect(charged == [measured[stage][k] for k in MEASURES], 'measured work drift ' + stage)
        if stage not in ('fields', 'reference'):
            _expect(charged == [reports[stage][k] for k in MEASURES], 'runner accounting ' + stage)
        _expect(0 < charged[0] <= _int(d['reserve']) <= balance, 'reservation overflow')
        spent += charged[0]
        balance -= charged[0]
        done.append(stage)
    _expect(spent == inbox['extra_branches'] and balance == inbox['unspent'], 'final balance')
    return spent


class _Counter:
    """Compare equivalent arms by the complete four-window branch, not merely survival."""
    def __init__(self):
        self.by_stage = defaultdict(Counter, survey=Counter({k:0 for k in MEASURES}))
        self.origins = {}
        self.keys = {}
        self.stage_roots = defaultdict(set)
        self.by_observer = defaultdict(Counter)
        self.replicas = Counter()
        self.pulse_pairs = set()
        self.control_roots = set()
        self.challenged = set()
        self.followed = set()
        self.survivors = set()
        self.susceptible = set()

    def add(self, stage, b, treatment, stats=None):
        s, f = b['seed'], b['field']
        _expect(s in self.origins, 'unregistered founder')
        prefix, source = self.origins[s]
        _expect(source and b['mode'] == (0 if treatment[0] in ('intact', 'birth') else 8),
                'unmatched controls or operation')
        t, d = 0, 0
        _expect(len(b['rows']) == 4, 'incomplete branch')
        for part, r in enumerate(b['rows'], 1):
            _expect((int(r['seed']), int(r['field']), int(r['mode']), r['prefix'], r['source_sha256'],
                     int(r['part']), int(r['start'])) ==
                    (s, f, b['mode'], prefix, source, part, 57600+t), 'branch identity')
            ticks, dec = _int(int(r['ticks']), 3600), _int(int(r['decisions']))
            _expect(ticks <= dec <= 512*ticks, 'activity outside tick envelope')
            t += ticks
            d += dec
        end = _int(int(b['rows'][-1]['active']), 512)
        _expect(t > 0 and (t == 14400 or end == 0), 'truncated live branch')
        self.challenged.add(s)
        self.stage_roots[stage].add(s)
        if stage != 'survey':
            self.followed.add(s)
        self.by_stage[stage].update(executions=1, challenge_world_ticks=t,
                                    challenge_agent_decisions=d)
        key = (s, f, *treatment)
        signature = _hash(b)
        if key in self.keys:
            self.by_observer[stage]['repeated_' + treatment[0]] += 1
            prior, observer, markers = self.keys[key]
            _expect(signature == prior, 'repeated branch disagrees')
            if treatment[0] == 'pulse':
                _expect({observer, stage} == {'timing', 'recovery'} and stats is not None
                        and stats == markers, 'pulse statistics disagree')
                self.replicas['pulse'] += 1
                self.pulse_pairs.add((s, treatment[2]))
            else:
                _expect(treatment in (('intact',), ('sustained',)) and f == s and observer == 'survey',
                        'unexpected repeat')
                self.replicas[treatment[0]] += 1
                self.control_roots.add(s)
        else:
            self.keys[key] = (signature, stage, stats)
        return end

    def summary(self):
        stages = {k:dict(v) for k,v in sorted(self.by_stage.items())}
        counts = Counter()
        for v in stages.values():
            counts.update(v)
        for stage, metrics in stages.items():
            metrics.update(self.by_observer[stage], distinct_origins=len(self.stage_roots[stage]))
        _expect(counts['executions'] == len(self.keys) + sum(self.replicas.values()),
                'challenge key reconciliation')
        return dict(stages=stages, distinct_founders=len(self.origins),
                    distinct_intact_only_survivors=len(self.susceptible),
                    challenge_arms=counts['executions'],
                    challenge_ticks=counts['challenge_world_ticks'],
                    challenge_decisions=counts['challenge_agent_decisions'],
                    challenge_keys=len(self.keys), distinct_challenged_origins=len(self.challenged),
                    distinct_followup_origins=len(self.followed),
                    repeated_intact_controls=self.replicas['intact'],
                    repeated_sustained_controls=self.replicas['sustained'],
                    origins_with_repeated_controls=len(self.control_roots),
                    repeated_timing_pulses=self.replicas['pulse'],
                    origins_with_repeated_pulses=len({s for s,_ in self.pulse_pairs}),
                    pulses_by_duration=dict(sorted(Counter(str(t) for _,t in self.pulse_pairs).items())))


def _survey(folder, plan, counts):
    design = _load(folder/'plan.json')
    n, first = plan['starts'], plan['first']
    _expect(0 <= first and 1 <= n <= 10000 and first+n <= 100000 and
            (design['first'], design['n'], design['start'], design['multiplier'], design['source'], design['arms']) ==
            (first, n, 2251000001, 15013, plan['engine'], [0,8]), 'founder block differs')
    seeds = [2251000001 + i*15013 for i in range(first, first+n)]
    table = _csv(folder/'origins.csv')
    _expect([int(x['seed']) for x in table] == seeds and
            {p.name for p in (folder/'data').glob('*.z')} == {str(s)+'.z' for s in seeds},
            'missing or duplicated founder')
    actual = Counter(starts=n)
    development = Counter()
    for s, row in zip(seeds, table):
        obs = _raw(folder/'data'/f'{s}.z')
        start = obs['start']
        tape = start['development']
        c = start['census']
        n0 = c['living']
        _expect(row['sha256'] == _hash(obs) and start['seed'] == s and
                row['source'] == start['source_sha256'] and row['prefix'] == start['prefix']
                and start['development_sha256'] == _hash(tape), 'trial identity')
        _expect(len(tape) == 24 and int(tape[-1]['active']) == int(row['living']) == n0 and
                bool(start['source_sha256']) == bool(n0), 'initial census')
        counts.origins[s] = (start['prefix'], start['source_sha256'])
        clock, actions, alive = 0, 0, 256
        for i,r in enumerate(tape,1):
            _expect((int(r['seed']), int(r['part']), int(r['start']), r['prefix']) ==
                    (s,i,clock,start['prefix']), 'wrong development trajectory')
            ticks, dec = _int(int(r['ticks']),2400), _int(int(r['decisions']))
            _expect(bool(alive) == bool(ticks) and ticks <= dec <= 512*ticks,
                    'invalid development activity')
            alive = _int(int(r['active']),512)
            _expect(not alive or ticks == 2400,'truncated development')
            clock += ticks
            actions += dec
        _expect((clock,actions) == (int(row['dev_ticks']),int(row['dev_decisions'])),
                'development ledger')
        development.update(development_ticks=clock, development_decisions=actions)
        if not n0:
            _expect(not obs['branches'] and not row['end'] and not row['restricted'],
                    'early loss has challenge')
            actual['extinct_before_challenge'] += 1
            continue
        _expect(len(obs['branches']) == 2, 'missing original pair')
        for b in obs['branches']:
            _expect(b['seed'] == b['field'] == s, 'survey field drift')
        ends = [counts.add('survey', b, _kind(mode)) for mode,b in zip((0,8),obs['branches'])]
        if ends[0]:
            counts.survivors.add(s)
            if not ends[1]:
                counts.susceptible.add(s)
        forecast = 3*c['carriers'] >= n0
        _expect(ends == [int(row['end']), int(row['restricted'])] and
                forecast == int(row['forecast']) == obs['pre_challenge']['forecast'], 'forecast or endpoint')
        actual.update(entrants=1, survived=int(bool(ends[0])), restricted_survivors=int(bool(ends[1])),
                      flagged=int(forecast), false_alarms=int(forecast and not ends[0]),
                      misses=int(not forecast and bool(ends[0])))
    actual.update(world_ticks=development['development_ticks']+counts.by_stage['survey']['challenge_world_ticks'],
                  agent_decisions=development['development_decisions']+counts.by_stage['survey']['challenge_agent_decisions'])
    summary = _load(folder/'summary.json')
    metrics = ('starts','entrants','extinct_before_challenge','survived','restricted_survivors',
               'flagged','false_alarms','misses','world_ticks','agent_decisions')
    _expect({k:actual[k] for k in metrics} == summary, 'survey totals')
    prefix = {v[0] for v in counts.origins.values()}
    sources = {v[1] for v in counts.origins.values() if v[1]}
    _expect(len(prefix) == n and len(sources) == actual['entrants'], 'repeated development identity')
    return summary, dict(development, distinct_prefixes=len(prefix), distinct_entry_states=len(sources))


def _panel(folder, reports, counts, index):
    complete = 'reference' in reports
    expected_waves = {'screen':16, 'prioritize':8, 'audit-sample':8}
    if complete:
        expected_waves['reference'] = 96
    fields = {2480000309+104729*(8*index+i) for i in range(8)}
    assigned, roots = {}, set()
    for path in sorted((folder/'journal').glob('[0-9]*.json')):
        event = _load(path)['event']
        if event['kind'] != 'done':
            continue
        name, query = event['key'], event['data']['query']
        _expect(name in expected_waves and len(query) == expected_waves.pop(name), 'wave size')
        for s,f in query:
            _expect((s,f) not in assigned and f in fields, 'reused or unknown panel cell')
            assigned[s,f] = 'reference' if name == 'reference' else 'fields'
            roots.add(s)
    _expect(not expected_waves and len(roots) == 16, 'missing panel wave or origin')
    _expect({p.name for p in (folder/'observations').glob('*.z')} ==
            {f'{s}_{f}_{m}.z' for s,f in assigned for m in (0,8)}, 'panel coverage')
    pairs = {}
    for (s,f),stage in assigned.items():
        ends=[]
        for m in (0,8):
            b = _raw(folder/'observations'/f'{s}_{f}_{m}.z')
            _expect((b['seed'],b['field'],b['mode']) == (s,f,m), 'panel arm mismatch')
            ends.append(counts.add(stage,b,_kind(m)))
        pairs[s,f] = ends
    screened = reports['fields']['metrics']
    def verify(metrics, costs, size):
        _expect(metrics['pairs'] == size and costs['executions'] == 2*size and
                metrics['ticks'] == costs['challenge_world_ticks'] and
                metrics['decisions'] == costs['challenge_agent_decisions'], 'panel cost')
    verify(screened,counts.by_stage['fields'],32)
    _expect({int(k) for k in reports['fields']['decisions']} == roots, 'panel screen membership')
    if complete:
        _expect(reports['reference']['adaptive'] == screened, 'adaptive snapshot changed')
        verify(reports['reference']['full'], counts.by_stage['fields'] + counts.by_stage['reference'],128)
        summary = _csv(folder/'pairs.csv')
        _expect(len(summary) == len(pairs) and
                {(int(r['seed']),int(r['field'])):[int(r['intact']),int(r['restricted'])]
                 for r in summary} == pairs, 'panel endpoints')
    return dict(origins=16, adaptive_pairs=32, additional_reference_pairs=96 if complete else 0)


def _probes(folder, stage, report, counts):
    rows = _csv(folder/'probes.csv')
    directory = folder/'records'
    roots=set(report['selected'])
    _expect(roots <= counts.susceptible and len(roots) == len(report['selected']) ==
            min(8,len(counts.susceptible)) and
            {int(r['origin']) for r in rows} == roots, 'probe root mismatch')
    _expect(len(rows) == len(list(directory.glob('*.z'))) and
            {p.name for p in directory.glob('*.z')} ==
            {r['origin']+'_'+r['probe']+'.z' for r in rows}, 'probe coverage mismatch')
    by_origin = defaultdict(set)
    for row in rows:
        s, name = int(row['origin']), row['probe']
        by_origin[s].add(name)
        rec = _raw(directory/f'{s}_{name}.z')
        b = rec['branch']
        _expect(b['seed'] == s and b['field'] == int(row['field']) and
                _hash(rec) == row['sha256'], 'probe identity')
        op, *args = rec['params']
        if stage == 'timing':
            _expect(b['field'] == s and op == row['kind'] and
                    args == [int(row[k]) for k in ('begin','stop','lag')], 'timing parameters')
            treatment = _pulse(rec)
        else:
            _expect(op == row['op'] and args == [json.loads(row['signature'])], 'mask parameters')
            treatment = (('intact',) if op == 'intact' else ('sustained',) if op in ('all','full')
                         else ('mask',op,*args[0]))
        _expect(counts.add(stage,b,treatment,rec.get('stats')) == int(row['end']), 'probe endpoint')
    required = ({'intact','full','independent','early512','late512','fourth'} if stage == 'timing'
                else {'intact','full','all','known','other','fourth'})
    _expect(all(required <= v for v in by_origin.values()), 'missing control')
    _expect(report['controls'] == 3*len(roots), 'control denominator')


def _pulse(rec):
    kind,a,b,lag = rec['params']
    if kind == 'intact':
        _expect((a,b,lag) == (0,14400,3), 'intact parameters')
        return ('intact',)
    if kind == 'full' or (kind == 'pulse' and b == 14400):
        _expect((a,b,lag) == (0,14400,3), 'sustained substitution parameters')
        return ('sustained',)
    _expect(kind == 'pulse' and 0 <= a < b <= 14400 and lag in (3,4), 'pulse parameters')
    return (kind,a,b,lag)


def _meters(folder, stage, counts):
    result = {}
    for p in sorted((folder/'records').glob('*.z')):
        s,f,t = map(int,p.stem.split('_'))
        rec = _raw(p)
        b = rec['branch']
        param = _pulse(rec)
        expected = ('intact',) if not t else ('sustained',) if t == 14400 else ('pulse',0,t,3)
        _expect(param == expected and len(rec['frames']) == len(DURATIONS) and
                (s,f) == (b['seed'], b['field']) and
                (s,f,t) not in result, 'meter identity')
        end = counts.add(stage,b,param,rec['stats'])
        result[s,f,t] = dict(end=end, frames=rec['frames'], release=rec['stats']['release'])
    for (s,f,t),v in result.items():
        if t in (0,14400):
            continue
        j = DURATIONS.index(t)
        _expect(v['frames'][:j+1] == result[s,f,14400]['frames'][:j+1] and
                v['frames'][j]['living'] == max(0,v['release']), 'restoration prefix')
    return result


def _recovery(folder, report, counts):
    meters = _meters(folder,'recovery',counts)
    model = _load(LOCKED_MODEL)
    _expect(not set(model['origins']).intersection(counts.origins) and
            model['selected'] == report['selected_rule'] and not report['training'],
            'training overlap or model change')
    selected = report['selected']
    _expect(set(selected) <= counts.susceptible and len(selected) == min(16,len(counts.susceptible)),
            'recovery origin selection')
    contexts = {(s,f) for s in selected for f in (s,2870000039,2870104800)}
    _expect(len(contexts) == 3*len(selected) and {k[:2] for k in meters} == contexts,
            'recovery field accounting')
    eligible = {(s,f) for s,f in contexts if meters[s,f,0]['end'] and not meters[s,f,14400]['end']}
    _expect(all((s,s) in eligible for s in selected), 'bad original controls')
    _expect(set(meters) == {(s,f,t) for s,f in contexts for t in (0,14400)} |
            {(s,f,t) for s,f in eligible for t in DURATIONS}, 'recovery grid')
    predictions = _load(folder/'predictions.json')
    _expect(set(predictions) == {f'{s}_{f}' for s,f in eligible}, 'missing prediction context')
    errors = defaultdict(Counter)
    grids = {}
    for s,f in sorted(eligible):
        kind = 'original' if s == f else 'additional'
        if s == f:
            grids[s] = {t:meters[s,f,t]['end'] for t in DURATIONS}
        for j,t in enumerate(DURATIONS):
            census = meters[s,f,14400]['frames'][j]
            expected = {}
            for rule in model['models']:
                feature = rule['feature']
                x = -t if feature == 'duration' else census[feature]
                expected[feature] = int(2*x >= rule['twice_cutoff'])
            _expect(expected == predictions[f'{s}_{f}'][str(t)],'pre-restoration forecast mismatch')
            for feature,pred in expected.items():
                errors[kind][feature] += int(pred != bool(meters[s,f,t]['end']))
    for kind in ('original','additional'):
        n = 5*sum((s == f) == (kind == 'original') for s,f in eligible)
        for rule in model['models']:
            feature = rule['feature']
            item = report[kind]['evaluation'][feature]
            _expect((item['n'], item['errors']) == (n,errors[kind][feature]), 'rule error count')
    return grids, dict(original_origins=len(selected), original_reversals=len(_targets(grids)),
                       additional_contexts=2*len(selected),
                       eligible_additional_contexts=len(eligible)-len(selected),
                       origins_with_eligible_additional_contexts=len({s for s,f in eligible if s!=f}),
                       selected_rule=model['selected'],
                       original_errors=errors['original'][model['selected']],
                       original_pulses=len(selected)*5,
                       additional_errors=errors['additional'][model['selected']],
                       additional_pulses=(len(eligible)-len(selected))*5)


def _targets(grids):
    selected = {}
    for s,grid in sorted(grids.items()):
        reversed_pairs = [(b-a,a,b) for a in DURATIONS for b in DURATIONS
                          if a < b and not grid[a] and grid[b]]
        if reversed_pairs:
            selected[s] = min(reversed_pairs)[1:]
    return selected


def _repeat(folder, report, counts, index, grids):
    selected = _targets(grids)
    _expect(report['original_reversals'] == len(selected), 'original reversal count')
    selected = dict(list(selected.items())[:3])
    fields = {3260000047 + 79031*(8*index+i) for i in range(8)}
    arms = _meters(folder,'repeat',counts)
    _expect(set(arms) == {(s,f,t) for s,(a,b) in selected.items()
                          for f in fields for t in (0,14400,a,b)}, 'repeat grid')
    rows = _csv(folder/'fields.csv')
    _expect(len(rows) == 8*len(selected) and
            {(int(r['origin']),int(r['field'])) for r in rows} ==
            {(s,f) for s in selected for f in fields}, 'repeat coverage')
    classifications = defaultdict(Counter)
    matches = defaultdict(Counter)
    for r in rows:
        s,f = int(r['origin']), int(r['field'])
        a,b = selected[s]
        _expect((int(r['short']),int(r['long'])) == (a,b), 'wrong targeted reversal')
        raw = [arms[s,f,t] for t in (0,14400,a,b)]
        endpoints = [v['end'] for v in raw]
        _expect([int(r[k]) for k in ('intact','sustained','short_end','long_end')] == endpoints and
                [int(r[k]) for k in ('short_at_release','long_at_release')] ==
                [v['release'] for v in raw[2:]], 'repeat endpoints')
        intact,loss,short,long = map(bool,endpoints)
        control = ('intact_failure','matched','sustained_only','sustained_survival')[intact + 2*loss]
        order = ('both_die','short_only','reversal','both_survive')[short + 2*long]
        _expect((r['control'],r['order']) == (control,order), 'repeat classifications')
        classifications[control][order] += 1
        if control == 'matched':
            matches[s][order] += 1
    def totals(c):
        return dict(n=sum(c.values()), reversal=c['reversal'], short_only=c['short_only'],
                    both_die=c['both_die'], both_survive=c['both_survive'],
                    ties=c['both_die']+c['both_survive'])
    _expect(report['selected_origins'] == len(selected) and report['all']['n'] == len(rows)
            and report['discovery_origins'] == len(grids) and
            set(report['per_origin']) == set(map(str,selected)), 'repeat denominator')
    for s in selected:
        _expect(totals(matches[s]) == report['per_origin'][str(s)]['by_control']['matched'],
                'origin-specific repeat denominator')
    for k in ('matched','intact_failure','sustained_only','sustained_survival'):
        _expect(totals(classifications[k]) == report['by_control'][k], 'repeat strata')
    _expect(totals(sum(classifications.values(),Counter())) == report['all'], 'all repeat contexts')
    matched = totals(classifications['matched'])
    return dict(discovery_origins=len(grids), original_reversals=len(_targets(grids)),
                selected_origins=len(selected), contexts=len(rows), matched=matched['n'],
                excluded=len(rows)-matched['n'], matched_longer_only=matched['reversal'],
                excluded_intact_failure=sum(classifications['intact_failure'].values()),
                excluded_sustained_only=sum(classifications['sustained_only'].values()),
                excluded_sustained_survival=sum(classifications['sustained_survival'].values()),
                matched_shorter_only=matched['short_only'], matched_ties=matched['ties'],
                matched_both_die=matched['both_die'], matched_both_survive=matched['both_survive'],
                per_origin={str(s):dict(short=a, long=b, contexts=8, matched=totals(matches[s]))
                            for s,(a,b) in selected.items()},
                origins_with_matched_controls=sum(bool(c) for c in matches.values()),
                origins_with_any_matched_reversal=sum(c['reversal']>0 for c in matches.values()))


def _validate_bundle(ends, stats):
    _expect(set(ends) == set(ROLES), 'incomplete event treatment')
    s,c,r,e = (bool(ends[k]) for k in ROLES)
    flags = dict(sham_survives=s, cancel_change=c!=s, reserved_change=r!=s,
                 allocation_sensitive=c!=r, extra_change=e!=s, any_change=not s==c==r==e)
    _expect(all(stats[k] == v for k,v in flags.items()), 'event contrast')
    return flags


def _births(folder, report, counts, index):
    directory=folder/'records'
    used=set()
    totals=Counter({k:0 for k in ('origins','logged_births','eligible_births','selected_births',
                                    'zero_copy_births','binary_changes','allocation_sensitive',
                                    'id_only_changes','origin_events_extended','suffix_contexts',
                                    'suffix_surviving_sham','suffix_pattern_matches')})
    _expect(set(report['selected']) <= counts.survivors and
            len(report['selected']) == len(report['review']) == min(2,len(counts.survivors)) and
            set(map(str,report['selected'])) == set(report['review']), 'event root coverage')
    allowed = {3400000247+65537*(4*index+i) for i in range(4)}
    for seed,case in report['review'].items():
        s=int(seed)
        def record(key):
            filename=f'{s}_{key}.z'
            _expect(filename not in used,'duplicate event arm')
            used.add(filename)
            rec=_raw(directory/filename)
            _expect((rec['branch']['seed'],rec['branch']['field']) == (s,s), 'wrong event origin')
            return rec
        base=record('trace_trace')
        _expect(base['op']=='trace' and base['until']==EVENT_WINDOW, 'event horizon')
        counts.add('births',base['branch'],('intact',))
        eligible={b['uid']:b for b in base['births'] if base['frames'][b['tick']]['living'] < 512}
        _expect((len(base['births']), len(eligible)) == (case['births_logged'], case['eligible_births']),
                'event scope')
        selected=case['selected']
        _expect(len({event['uid'] for event in selected.values()}) == len(selected) <= 3 and
                set(selected)==set(case['ends'])==set(case['results']), 'event selection')
        focal=case['suffix_target']
        _expect((focal is None and not case['suffix_ends']) or
                (focal in selected and set(map(int,case['suffix_ends'])) == allowed), 'suffix scope')
        totals.update(origins=1, logged_births=len(base['births']), eligible_births=len(eligible))
        for kind,event in selected.items():
            _expect(event == eligible[event['uid']], 'ineligible event')
            t=event['tick']
            totals.update(selected_births=1,zero_copy_births=int(not event['copies']))
            def bundle(suffix, ends):
                for role in ROLES:
                    label = kind if suffix is None else kind+'_'+str(suffix)
                    rec=record(f'{label}_{role}')
                    _expect((rec['op'], rec['target'], rec['suffix'], rec['until']) ==
                            (role,event,suffix,EVENT_WINDOW),
                            'event condition')
                    kept=role in ('extra','sham')
                    fee=15 if kept else 0
                    shift={'sham':1,'cancel':0,'reserve':1,'extra':2}[role]
                    _expect(rec['receipt']==dict(hit=1,committed=int(kept),next_id=event['uid']+shift,
                             after_a=event['energy_a']-fee,after_b=event['energy_b']-fee),
                            'event receipt')
                    _expect(rec['frames'][:t] == base['frames'][:t], 'event prehistory')
                    if suffix is not None:
                        _expect(rec['frames'][t] == event_frames[role], 'suffix timing')
                    else:
                        event_frames[role]=rec['frames'][t]
                    treatment = (('intact',) if suffix is None and role=='sham'
                                 else ('birth',role,t,event['uid'],suffix))
                    _expect(counts.add('births',rec['branch'],treatment) == ends[role],'event endpoint')
            event_frames={}
            bundle(None,case['ends'][kind])
            stats=case['results'][kind]
            flags=_validate_bundle(case['ends'][kind],stats['original'])
            totals.update(binary_changes=int(flags['any_change']),
                          allocation_sensitive=int(flags['allocation_sensitive']),
                          id_only_changes=int(flags['extra_change']))
            if focal==kind:
                _expect(flags['any_change'], 'unjustified suffix extension')
                matched=patterns=0
                pattern=tuple(bool(case['ends'][kind][k]) for k in ROLES)
                for key,ends in case['suffix_ends'].items():
                    bundle(int(key),ends)
                    matched+=bool(ends['sham'])
                    patterns+=tuple(bool(ends[k]) for k in ROLES)==pattern
                _expect((stats['suffixes'],stats['sham_survived'],stats['failed_shams'],
                         stats['complete_pattern_repeats']) == (4,matched,4-matched,patterns),
                        'repeated event denominator')
                totals.update(origin_events_extended=1, suffix_contexts=4, suffix_surviving_sham=matched,
                              suffix_pattern_matches=patterns)
            else:
                _expect(stats['suffixes']==0,'spurious event suffix')
        _expect((focal is not None) == any(x['original']['any_change'] for x in case['results'].values()),
                'event extension omitted')
    _expect(used == {p.name for p in directory.glob('*.z')},'event coverage')
    return dict(totals)


def check(path):
    """Validate one completed mission and return a small JSON-compatible report."""
    root=Path(path)
    plan=_load(root/'mission.json')
    inbox=_load(root/'inbox.json')
    decisions=inbox['decisions']
    expected_files={f"{i:02d}-{d['stage']}.receipt.json":d for i,d in enumerate(decisions,1)}
    _expect(set(expected_files)=={p.name for p in root.glob('*.receipt.json')},
            'unrecognized or missing receipt')
    for name,item in expected_files.items():
        _expect(item==_load(root/name),'inbox and receipt differ')
        note = {k:v for k,v in item.items() if k not in (*MEASURES,'report_digest')}
        _expect(note == _load(root/name.replace('.receipt.json','.json')), 'changed stage intent')
    reports={}
    def folder(stage):
        return root/FOLDERS[stage]/'run'
    for d in decisions:
        if d['action']=='run':
            k=d['stage']
            reports[k]=_load(folder(k)/REPORTS.get(k,'report.json'))
    counts=_Counter()
    census,development=_survey(root/'samples'/'run',plan,counts)
    _expect(census==inbox['survey'],'inbox survey totals')
    result=dict(index=plan['index'],first=plan['first'],starts=plan['starts'],
                engine=plan['engine'],controller=plan['controller'],
                mission=_hash(plan),inbox=_hash(inbox),survey=census,development=development)
    grids={}
    # Attribute identical pulse requests to the later observer in the mission.
    for stage, report in reports.items():
        if stage == 'fields':
            result['field_search']=_panel(folder(stage), reports, counts, plan['index'])
        elif stage in ('masks','timing'):
            _probes(folder(stage),stage,report,counts)
        elif stage == 'recovery':
            grids,result['recovery']=_recovery(folder(stage),report,counts)
        elif stage == 'repeat':
            _expect(grids,'repeat without grid')
            result['repeat']=_repeat(folder(stage),report,counts,plan['index'],grids)
        elif stage == 'births':
            result['events']=_births(folder(stage),report,counts,plan['index'])
    extra=_check_accounting(plan, inbox, reports, counts, len(_targets(grids)))
    metrics=counts.summary()
    _expect(metrics['challenge_arms']==2*census['entrants']+extra and
            metrics['distinct_challenged_origins']==census['entrants'], 'original and extra branches')
    result.update(**metrics, extra_branches=extra, unspent=inbox['unspent'],
                  measured_ticks=development['development_ticks']+metrics['challenge_ticks'],
                  measured_decisions=development['development_decisions']+metrics['challenge_decisions'])
    return result


def aggregate(reports):
    """Total disjoint founder ranges only. Contexts and measurements stay separate."""
    reports=list(reports)
    _expect(reports,'at least one mission required')
    roots=set()
    out=Counter()
    sections={k:Counter() for k in ('events','repeat','survey','recovery')}
    stages=defaultdict(Counter)
    pulses=Counter()
    for r in reports:
        _expect(r['engine']==reports[0]['engine'] and r['controller']==reports[0]['controller'],
                'do not pool runs with different engine or controller revisions')
        first,n=r['first'],r['starts']
        idx=range(first,first+n)
        _expect(not roots.intersection(idx),'founder ranges overlap')
        roots.update(idx)
        for stage,metrics in r['stages'].items():
            stages[stage].update(metrics)
        pulses.update(r['pulses_by_duration'])
        for k in ('challenge_arms','challenge_ticks','challenge_decisions','challenge_keys',
                  'distinct_intact_only_survivors',
                  'distinct_challenged_origins','distinct_followup_origins','repeated_intact_controls',
                  'repeated_sustained_controls','origins_with_repeated_controls',
                  'repeated_timing_pulses','origins_with_repeated_pulses','extra_branches',
                  'unspent','measured_ticks','measured_decisions'):
            out[k]+=r[k]
        for k, counter in sections.items():
            if k in r:
                counter.update({name:v for name,v in r[k].items() if type(v) is int})
    result=dict(missions=len(reports),distinct_founders=len(roots),
                stages={k:dict(v) for k,v in stages.items()},pulses_by_duration=dict(pulses),**dict(out))
    for label,totals in sections.items():
        if totals:
            result[label]=dict(totals)
    if 'recovery' in result:
        names={r['recovery']['selected_rule'] for r in reports if 'recovery' in r}
        _expect(len(names)==1, 'multiple recovery rules')
        result['recovery']['selected_rule']=next(iter(names))
    return result
