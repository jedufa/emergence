"""Read-only founder traces for completed local missions."""
from collections import defaultdict
from pathlib import Path
import csv
import fcntl
import json
import os

import crosscheck
from coordinator.attention import evaluate
from coordinator.signals import review
from prospect import policy
from prospect.sim import brief, read_data, require
from prospect.survey import checked, tabulate


FILTERS = ('issues', 'all', 'early-loss', 'entrants', 'survivors', 'restricted',
           'misses', 'false-alarms', 'queue-misses', 'unreviewed', 'unfollowed',
           'cases', 'followed', 'reference-misses', 'recovery-errors')


def _read(path):
    return json.loads(path.read_bytes())


def _verdict(prediction, actual):
    if prediction is None or actual is None:
        return None
    if actual:
        return 'hit' if prediction else 'miss'
    return 'false alarm' if prediction else 'correct rejection'


class _Catalog:
    def __init__(self, root):
        self.root = root
        self.plan = _read(root/'mission.json')
        self.inbox = _read(root/'inbox.json')
        self.attention = _read(root/'attention.json')
        audit = crosscheck.check(root)
        self.meta = dict(root=str(root), objective=self.plan['objective'],
                         first=self.plan['first'], starts=self.plan['starts'],
                         mission_sha256=audit['mission'], inbox_sha256=audit['inbox'],
                         checks=['crosscheck','survey observations','attention','inbox review'])
        self.rows = {}
        self.indices = {}
        for i in range(self.plan['first'],self.plan['first']+self.plan['starts']):
            seed = 2251000001+15013*i
            self.indices[seed] = i
            self.rows[seed] = checked(read_data(self._source(seed)),seed)
        require(tabulate(list(self.rows.values())) == (root/'samples/run/origins.csv').read_bytes(),
                'survey rows differ from observations')
        require(self.attention == evaluate(list(self.rows.values())), 'attention differs from survey')
        self.receipts = {d['stage']:d for d in self.inbox['decisions']}
        self.reports = {}
        self.records = defaultdict(lambda:defaultdict(list))
        self.waves = {}
        self.reference_misses = {}
        self.restoration = defaultdict(list)
        for k,d in self.receipts.items():
            if d['action'] != 'run':
                continue
            folder = self._folder(k)
            self.reports[k] = _read(folder/crosscheck.REPORTS.get(k,'report.json'))
            if k == 'fields':
                self._panels(folder)
            elif k != 'reference':
                for p in sorted((folder/'records').glob('*.z')):
                    seed = int(p.stem.split('_')[0])
                    self.records[seed][k].append(p)
            if k == 'recovery':
                self._forecasts(folder)
        for k,report in self.reports.items():
            if k == 'reference':
                continue
            ids = (report['decisions'] if k=='fields' else
                   report['per_origin'] if k=='repeat' else report['selected'])
            require(set(map(int,ids)) == {s for s,v in self.records.items() if k in v},
                    'selection and raw records differ for '+k)
        require(sum(len(paths) for v in self.records.values() for paths in v.values()) ==
                audit['extra_branches'], 'unaccounted follow-up observations')
        expected = review(list(self.rows.values()),self.reports)
        require(all(v==self.inbox[k] for k,v in expected.items()),'inbox differs from recorded review')
        self.cases = {c['origin']:c for c in self.inbox['cases']}
        self.coverage = {c['seed'] for c in self.inbox['coverage']}
        self.ranks = {k:{s:i for i,s in enumerate(v['seeds'],1)}
                      for k,v in self.attention['budgets'].items()}

    def _source(self, seed):
        return self.root/'samples/run/data'/f'{seed}.z'

    def _folder(self, stage):
        return self.root/crosscheck.FOLDERS[stage]/'run'

    def _relative(self, path):
        return str(path.relative_to(self.root))

    def _panels(self, folder):
        pairs = defaultdict(list)
        for path in sorted((folder/'journal').glob('[0-9]*.json')):
            e = _read(path)['event']
            if e['kind'] != 'done':
                continue
            stage = 'reference' if e['key']=='reference' else 'fields'
            for s,f in e['data']['query']:
                pair = [folder/'observations'/f'{s}_{f}_{m}.z' for m in (0,8)]
                self.records[s][stage].extend(pair)
                self.waves[s,f] = e['key']
                a,b = (brief(read_data(p))['end'] for p in pair)
                pairs[s].append(dict(intact=a,restricted=b,stage=stage))
        for s,observations in pairs.items():
            early = policy.find(self.rows[s],[p for p in observations if p['stage']=='fields'])
            require(early == self.reports['fields']['decisions'][str(s)],'adaptive field evidence changed')
            if any(p['stage']=='reference' for p in observations):
                full = policy.find(self.rows[s],observations)
                self.reference_misses[s] = [k for k in policy.EVENTS if full[k] and not early[k]]

    def _forecasts(self, folder):
        rule = self.reports['recovery']['selected_rule']
        for key,grid in _read(folder/'predictions.json').items():
            s,f = map(int,key.split('_'))
            for duration,models in grid.items():
                p = folder/'records'/f'{key}_{duration}.z'
                end = brief(read_data(p)['branch'])['end']
                self.restoration[s].append(dict(field=f,duration=int(duration),rule=rule,
                    predicted_survival=bool(models[rule]),end=end,verdict=_verdict(models[rule],end),
                    observation=self._relative(p)))

    def _summary(self,s):
        r = self.rows[s]
        structural = _verdict(r['forecast'],r['end'])
        behavioral = _verdict(r['behavioral'],r['end'])
        observed = self.records.get(s,{})
        queue = self.ranks['combined'].get(s)
        review_state = ('priority' if s in self.inbox['decision_first'] else 'case' if s in self.cases
                        else 'coverage' if s in self.coverage else None)
        return dict(index=self.indices[s], seed=s, living=r['living'], intact=r['end'],
                    sustained=r['restricted'], structural=structural, behavioral=behavioral,
                    combined_rank=queue, combined_miss=bool(r['end'] and queue is None),
                    review=review_state, followup_arms=sum(map(len,observed.values())),
                    studies=list(observed), reference_misses=self.reference_misses.get(s),
                    recovery_errors=(sum(v['verdict'] in ('miss','false alarm') for v in self.restoration[s])
                                     if s in self.restoration else None))

    def listing(self, group, offset, limit):
        require(group in FILTERS and offset>=0 and limit>=1,'invalid filter, offset or limit')
        def matches(x):
            errors = {x['structural'],x['behavioral']}
            survivor = bool(x['intact'])
            missing = bool(x['reference_misses'] or x['recovery_errors'])
            case = x['review'] in ('priority','case')
            return {'all':True, 'early-loss':not x['living'], 'entrants':bool(x['living']),
                    'survivors':survivor, 'restricted':bool(x['sustained']),
                    'misses':'miss' in errors, 'false-alarms':'false alarm' in errors,
                    'queue-misses':x['combined_miss'], 'cases':case,
                    'unreviewed':survivor and x['review'] is None,
                    'unfollowed':survivor and not x['studies'], 'followed':bool(x['studies']),
                    'reference-misses':bool(x['reference_misses']),
                    'recovery-errors':bool(x['recovery_errors']),
                    'issues':bool(case or x['combined_miss'] or missing or
                                  errors.intersection(('miss','false alarm')))}[group]
        rows = [r for s in self.rows if matches(r:=self._summary(s))]
        return dict(**self.meta,filter=group,matched=len(rows),offset=offset,
                    rows=rows[offset:offset+limit])

    def _observation(self, stage, path):
        data = read_data(path)
        b = data.get('branch',data)
        item = dict(path=self._relative(path),**brief(b))
        if stage in ('fields','reference'):
            item['wave'] = self.waves[b['seed'],b['field']]
        elif stage == 'births':
            target = data['target']
            item.update(operation=data['op'],suffix=data['suffix'],
                        target={k:target[k] for k in ('tick','uid','copies')} if target else None)
        else:
            item['params'] = data['params']
            if 'stats' in data:
                item['stats'] = data['stats']
        return item

    def _study(self, s, k):
        d = self.receipts.get(k)
        if d is None:
            return dict(status='not requested')
        if d['action']=='skip':
            return dict(status='skipped',reason=d['reason'])
        report = self.reports[k]
        paths = self.records.get(s,{}).get(k)
        if not paths:
            status = 'not selected'
            if not self.rows[s]['living'] or ('eligible' in report and s not in report['eligible']):
                status = 'ineligible'
            return dict(status=status)
        info = dict(status='measured',observations=[self._observation(k,p) for p in paths],
                    report=self._relative(self._folder(k)/crosscheck.REPORTS.get(k,'report.json')))
        if k=='fields':
            info['decision'] = report['decisions'][str(s)]
        elif k=='reference':
            info['new_findings'] = self.reference_misses[s]
        elif k=='recovery':
            info.update(forecasts=self.restoration[s],predictions='release/run/predictions.json')
        elif k=='repeat':
            info['comparison'] = report['per_origin'][str(s)]
            with (self._folder(k)/'fields.csv').open(newline='') as stream:
                info['fields'] = [dict(field=int(r['field']),control=r['control'],order=r['order'],
                                       short=int(r['short']),long=int(r['long']))
                                  for r in csv.DictReader(stream) if int(r['origin'])==s]
        else:
            info['review'] = report['review'][str(s)]
        return info

    def trace(self, s):
        first = self.plan['first']
        require(s in self.rows, f'founder outside this mission. Use a global index from {first} '
                f'through {first+self.plan["starts"]-1}')
        row = self.rows[s]
        path = self._source(s)
        raw = read_data(path)
        queues = {k:dict(rank=ranks.get(s),size=len(ranks),
                         missed_survivor=s in self.attention['budgets'][k]['missed'])
                  for k,ranks in self.ranks.items()} if row['living'] else None
        return dict(**self.meta,founder=self._summary(s),survey=row,observation=self._relative(path),
                    original_arms=[brief(v) for v in raw['branches']],attention=queues,
                    case=self.cases.get(s),studies={k:self._study(s,k) for k in crosscheck.FOLDERS})


def query(root, *, seed=None, index=None, group=None, limit=20, offset=0):
    """Look up one numeric seed, one global founder index, or a page of filtered results."""
    require(sum(v is not None for v in (seed,index,group))<=1,'choose one lookup mode')
    root = Path(root).resolve()
    fd = os.open(root,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
        catalog = _Catalog(root)
        if index is not None:
            seed = 2251000001+15013*index
        if seed is not None:
            return catalog.trace(seed)
        return catalog.listing(group or 'issues',offset,limit)
    finally:
        os.close(fd)
