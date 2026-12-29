"""One vote per assigned pool for the two secondary endpoints in VALIDATE.md."""
import argparse
import csv
from . import report as q, order
from .. import report as r, assay as a


def analyze(repeat=False):
    base = q.g.HERE/'repeat' if repeat else q.g.HERE
    arms = q.ARMS
    ids = q.g.g.REPEAT if repeat else q.g.g.IDS
    flags = {k:set() for k in ('occupied','draw_order','pool_gradient','same','draw_gradient','draw_both')}
    with (base/'hits.csv').open() as f:
        for x in csv.DictReader(f):
            if 'birth_full' not in x['traits'].split('+'):
                continue
            key = int(x['pool']),x['arm']
            flags['pool_gradient'].add(key)
            if order.search(x['code']):
                flags['same'].add(key)
    matched = {}
    with (base/'assessment.csv').open() as f:
        for x in csv.DictReader(f):
            if not int(x['live']):
                continue
            key = int(x['pool']),x['arm']
            flags['occupied'].add(key)
            if 31 in (int(x['negative']),int(x['positive'])):
                flags['draw_gradient'].add(key)
            result=order.search(x['draw'])
            if result is not None:
                flags['draw_order'].add(key)
                matched[str(key[0])+key[1]]=result
                if key in flags['draw_gradient']:
                    flags['draw_both'].add(key)
    out={}
    for name in ('all','mutual'):
        keep=[i for i in ids if name=='all' or all((i,k) in flags['occupied'] for k in arms)]
        record={}
        for metric,labels in flags.items():
            n,m = [{i for i in keep if (i,k) in labels} for k in arms]
            record[metric] = dict(matched=len(n),exposed=len(m),both=len(n&m),
                                  **r.compare([int(i in m)-int(i in n) for i in keep]))
        out[name]=dict(n=len(keep),**record)
    out['draws']=matched
    return out


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repeat',action='store_true')
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    base=q.g.HERE/'repeat' if args.repeat else q.g.HERE
    out=analyze(args.repeat)
    r.save(base/'confirm.json',out,args.write)
    print(out['all'])
