"""Generate an offline reader for three focused, already archived comparisons."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
if not __package__:
    sys.path.insert(0,str(EXP.parents[3]))
from examples.research.duet.experience.linkage.pivot.ancestry import analyze as history
from examples.research.duet.experience.linkage.pivot.dissect import analyze as a
from examples.research.duet.experience.upkeep.run import require

SOURCE = '00faebf5a47bb058a61db9016518339f70131a02'
PIVOT = '3860460236_3941358952.json'
D = 'duplication/access/decisions/'


def records():
    files = {}

    def text(path):
        b = (EXP/path).read_bytes()
        files[path] = sha256(b).hexdigest()
        return b.decode()

    def rows(path):
        return list(csv.DictReader(text(path).splitlines()))

    branches = rows('natural_ties/data/episodes.csv')
    expected = rows('natural_ties/measurement/forecast.csv')
    groups = {}
    for r in branches:
        key = (int(r['seed']),int(r['field']))
        record = groups.setdefault(key,{})
        require(r['branch'] not in record,'duplicate')
        record[r['branch']] = [int(r['ticks']),int(r['live'])]
    require(len(expected)==len(groups)==57 and len(branches)==399,'field count')
    fields = []
    for r in expected:
        s,f = int(r['seed']),int(r['field'])
        actual = groups.pop((s,f))
        require(len(actual)==7 and all(bool(n)==(k not in ('C_all','C_tie'))
                                       for k,(_,n) in actual.items()),'field outcome')
        fields.append([s,f,int(r['C_tie']),actual])
    require(len({x[0] for x in fields})==19 and sum(x[2] for x in fields)==45,'forecast')
    pivot = json.loads(text('linkage/pivot/data/'+PIVOT))
    direct = json.loads(text('linkage/pivot/dissect/data/'+PIVOT))
    ancestry = json.loads(text('linkage/pivot/ancestry/data/'+PIVOT))
    _,marks = history.compare(pivot,ancestry,direct,history.study.run.sources())
    require({q['locus']:q['exact_step'] for q in marks if q['required_at_high'] and q['path']=='high'}
            =={'input_5':56583,'motor_5_5':55823},'ancestry')
    v, = direct['observations']
    require(a.observe(pivot['event'],v) is not None,'observation')
    n,old = a.decode(v['low'])
    _,new = a.decode(v['high'])
    changes = [k for k in old if old[k]!=new[k]]
    require(changes==[('input',5),('motor',5,5),('edge',5,2)],'terms')
    require([old[k] for k in changes]==[0,0,0] and [new[k] for k in changes]==[1,1,-1],'values')
    scores = []
    for mask in range(8):
        g = dict(old)
        g.update({k:new[k] for i,k in enumerate(changes) if mask>>i&1})
        h,p = a.evaluate(n,g,v)
        require(p.index(max(p))==int(v['actions'][mask]),'comparison')
        scores.append([h[-1],p[0],p[5]])
    futures = []
    for lo,hi in zip(pivot['low_fields'],pivot['high_fields'],strict=True):
        require(lo['field']==hi['field'],'field pair')
        futures.append([lo['field'],lo['living'],hi['living']])
    require(len(futures)==17 and futures[0][1:]==[405,0],'selected case')
    require(sum(bool(l) and not h for _,l,h in futures[1:])==4 and
            sum(not l and bool(h) for _,l,h in futures[1:])==4,'replication')
    observed = rows(D+'measured.csv')
    edits = [[k,*[int(next(r for r in observed if r['rule']==k and r['group']==g)['changed'])/32
                   for g in ('input','motor')]] for k in ('blank','silent','random','relative','transfer')]
    result = json.loads(text(D+'residual.json'))['choices']
    edits.append(['residual',result['input'],result['motor']])
    example = json.loads(text(D+'examples.json'))['relative']
    native = next(r for r in rows(D+'native.csv') if all(r[k]==example[k] for k in ['field','comparison']))
    values = list(map(int,native['native'].split()))
    margin = [[values[i]+example[mode][i] for i in [5,6]] for mode in ('stored','edited')]
    require(margin==[[1243,1338],[1435,1146]],'example')
    return dict(fields=fields,scores=scores,futures=futures,edits=edits,margin=margin,files=files)


def render():
    page = (HERE/'reader.html.in').read_text()
    data = json.dumps(records(),separators=(',',':'),sort_keys=True)
    require('<' not in data and page.count('@@DATA@@')==1,'template')
    return page.replace('@@DATA@@',data).replace('@@REV@@',SOURCE).encode()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    payload = render()
    if args.check:
        require(payload==args.out.read_bytes(),'page changed')
    else:
        with args.out.open('xb') as f:
            f.write(payload)
    print(sha256(payload).hexdigest())
