"""Verify every early choice, transmission, reciprocal substitution and alternate replay."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.activation import run as r
from examples.research.duet.experience.duplication import analyze as a
from examples.research.duet.experience.upkeep.run import require

DATA = HERE/'data'


def key(x):
    return int(x['seed']),int(x['mode'])


def read(path,header):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames==header,'schema')
        for d in reader:
            require(None not in d and None not in d.values(),'column count')
            yield d


def vector(x,n,limit=None):
    v = list(map(int,x.split()))
    require(len(v)==n and (limit is None or all(abs(i)<=limit for i in v)),'vector')
    return v


def kind(w):
    return ('neither','own','partner','both')[int(w['own'])+2*int(w['partner'])]


def reverses(e,w):
    return w['restore']==e['blank'] and w['add']==e['real']


def changed(w):
    n = 1+int(w['unit'])
    before,current,blank = [vector(w[k],n,3) for k in ('original','current','control')]
    diff = [i for i in range(n) if current[i]!=blank[i]]
    require(diff and all(before[i] in (-1,1) for i in diff),'origin of differing allele')
    return any(before[i]!=current[i] for i in diff)


def validate(e,rows,full):
    step,ticks,age = (int(e[k]) for k in ('step','ticks','age'))
    require(1<=ticks<=4800 and 0<=int(e['living'])<=512,'time')
    require(0<=int(e['populated'])<=int(e['eligible']),'opportunities')
    require(bool(rows)==bool(step),'trace')
    if full:
        b = full[key(e)]
        for label in ('first_mark','first_open'):
            require(int(e[label])==(b[label] if b[label]<=ticks else 0),'first occurrence')
        if not step:
            require(ticks==min(4800,b['ticks']) and int(e['living'])==b['at4800'],'no change')
    if not step:
        require([e[k] for k in r.DECISION[3:11]]==['-1','0','0','-1','-1','','',''],'null trace')
        return
    require(step==ticks and 0<=int(e['slot'])<512 and int(e['uid'])>256 and age>0,'identity')
    require(e['real']!=e['blank'] and all(int(e[k]) in range(7) for k in ('real','blank')),'choice')
    vector(e['history'],min(6,age))
    x,y = (vector(e[k],7) for k in ('scores','alt_scores'))
    require(all(v%96==0 for v in x+y) and x[int(e['real'])]-y[int(e['real'])]>
            x[int(e['blank'])]-y[int(e['blank'])],'margin')
    require(len({(w['side'],w['unit']) for w in rows})==len(rows),'repeated row')
    for w in rows:
        i,t,h = (int(w[k]) for k in ('unit','written','hops'))
        require(0<=int(w['template'])<i<=5 and 0<int(e['first_mark'])<=t and
                0<=h<=step-1-age-t and 256<int(w['writer'])<=int(e['uid']),'ancestry')
        changed(w)
        if not h:
            require(w['writer']==e['uid'] and t==step-age-1 and w['restore']==e['real'] and
                    w['add']==e['blank'] and kind(w)=='neither','fresh silent row')
        else:
            require(w['writer']!=e['uid'],'reused identity')
        require(all(int(w[k]) in range(7) for k in ('restore','add')),'private decisions')
        require(w['side'] in ('0','1'),'phase')
        side = int(w['side'])
        for label,index in [('own',side),('partner',1-side)]:
            weights = vector(w['motor'+str(index)],7,3)
            require(int(w[label])==int(min(weights)!=max(weights)),'motor contrast')
    if len(rows)==1:
        require(reverses(e,rows[0]),'sole row must restore both actions')


def archive(folder,partial=False):
    events = list(read(folder/'events.csv',r.DECISION))
    records = defaultdict(list)
    for w in read(folder/'rows.csv',r.ROWS):
        records[key(w)].append(w)
    expected = r.KEYS[:len(events)] if partial else r.KEYS
    require([key(e) for e in events]==expected and set(records)<=set(expected),'cohort')
    return events,records


def selected(events):
    result = []
    for mode in ('1','2'):
        for hit in (False,True):
            group = [key(e) for e in events if e['mode']==mode and bool(int(e['step']))==hit]
            require(len(group)>=3,'control subset')
            result.extend(group[:3])
    return sorted(result)


def receipt(events,records,exe=None):
    index = {key(e):e for e in events}
    for k in selected(events):
        expected = [list(index[k].values()),*[list(w.values()) for w in records[k]]]
        if exe:
            head,rows = r.one(exe,k)
            require([head,*rows]==expected,'alternate trace')
        yield [*k,sha256(a.encode(expected[0],expected[1:])).hexdigest()]


def tabulate(events,records):
    summary,examples,motors,actions = [],[],[],[]
    for mode in (1,2):
        group = [e for e in events if int(e['mode'])==mode]
        hits = sorted((e for e in group if int(e['step'])),key=lambda e:(int(e['step']),key(e)))
        rows = [(e,w) for e in hits for w in records[key(e)]]
        strict = [(e,w) for e,w in rows if reverses(e,w)]
        hist = Counter((e['blank'],e['real']) for e in hits)
        actions.extend([mode,*pair,c] for pair,c in sorted(hist.items()))
        count = lambda k:sum(bool(int(e[k])) for e in group)
        summary.append([mode,len(group),count('eligible'),count('populated'),len(hits),
                        sum(int(e['step'])<=2400 for e in hits),
                        sum(int(e['step'])>2400 for e in hits),
                        len(group)-len(hits),sum(not int(e['step']) and not int(e['living']) for e in group),
                        len(rows),len(strict),len({key(e) for e,w in strict}),
                        sum(changed(w) for e,w in strict)])
        for label in ('own','partner','both','neither'):
            subset = [(e,w) for e,w in rows if kind(w)==label]
            both = [(e,w) for e,w in subset if reverses(e,w)]
            motors.append([mode,label,len(subset),len(both),sum(changed(w) for e,w in both)])
            for name,group2 in [('any',subset),('strict',both)]:
                if group2:
                    e,w = group2[0]
                    examples.append([mode,label,name,e['seed'],e['step'],e['uid'],w['side'],w['unit'],
                                     w['writer'],w['written'],w['hops'],e['blank'],e['real']])
    return {
        'summary.csv':a.encode(('mode starts eligible written changed early late unchanged '
                                'unchanged_extinct rows reciprocal_rows reciprocal_events changed_inputs').split(),
                               summary),
        'actions.csv':a.encode('mode blank real count'.split(),actions),
        'motors.csv':a.encode('mode contrast rows reciprocal changed_inputs'.split(),motors),
        'examples.csv':a.encode(('mode contrast criterion seed step uid side unit writer written '
                                 'hops blank real').split(),examples)}


def verify(folder,record,replay,panel,partial=False):
    events,rows = archive(folder,partial)
    full = {}
    if panel:
        raw = list(a.read(panel))
        a.check(raw,r.r.SEEDS)
        full = {key(b):b for b in raw}
    for e in events:
        validate(e,rows[key(e)],full)
    data = tabulate(events,rows)
    with tempfile.TemporaryDirectory() as work:
        exe = r.build(Path(work),True) if replay else None
        data['alternate.csv'] = a.encode(['seed','mode','trace_sha256'],receipt(events,rows,exe))
    for name,payload in data.items():
        path = folder/name
        if record:
            require(replay and not partial,'replay before recording')
            with path.open('xb') as f:
                f.write(payload)
        if not partial:
            require(path.read_bytes()==payload,'changed '+name)
    print(data['summary.csv'].decode(),data['motors.csv'].decode())


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=DATA)
    cli.add_argument('--panel',type=Path)
    cli.add_argument('--record',action='store_true')
    cli.add_argument('--replay',action='store_true')
    opts = cli.parse_args()
    verify(opts.data,opts.record,opts.replay,opts.panel)
