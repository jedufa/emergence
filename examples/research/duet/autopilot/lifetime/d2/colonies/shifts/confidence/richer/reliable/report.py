"""Pair noisy versus reliable at the same hidden switch probability."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import io
from .generate import HERE
from .. import order, report as q
from ... import report as r, ledger as l, assay as a


def assay(root,orig,ids):
    folder=root/'ledger'
    ref=q.warm(orig/'ledger')
    a.check(q.warm(folder)==ref,'different start')
    raw=l.read(folder,ids,rich=True,reliable=True)
    old=l.read(orig/'ledger',ids,rich=True)
    hits={k:set() for k in ('occupied','draw_order','pool_gradient')}
    n=live=0
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['pool','exposed','reliable','distinct','carriers','draw','order','birth_full'])
    with (orig/'hits.csv').open() as f:
        for x in csv.DictReader(f):
            if x['arm']=='exposed' and 'birth_full' in x['traits'].split('+'):
                hits['pool_gradient'].add((int(x['pool']),1))
    for i in ids:
        s=raw[i,2]
        t=old[i,1]
        a.check(s['initial']==t['initial'] and s['start']==t['start'],'different split')
        n+=len(s['hist'])
        live+=s['live']
        for j,row in ((1,t),(2,s)):
            if row['live']:
                hits['occupied'].add((i,j))
                if order.search(row['code']):
                    hits['draw_order'].add((i,j))
        count=0
        for code,weight in s['hist'].items():
            m=a.archive.machine(code, True)
            if any(a.gradient(m,k)==31 for k in a.SIGNS):
                count+=weight
        if count:
            hits['pool_gradient'].add((i,2))
        w.writerow([i,t['live'],s['live'],len(s['hist']),count,s['code'],
                    int((i,2) in hits['draw_order']),int(bool(count))])
    out=dict(assigned=len(ids),distinct=n,bodies=live,warm_sha256=ref,
             census_sha256=sha256(b''.join(
                 p.read_bytes() for p in sorted(folder.glob('*.txt')))).hexdigest())
    for name in ('all','mutual'):
        keep=[i for i in ids if name=='all' or all((i,j) in hits['occupied'] for j in (1,2))]
        scores={}
        for k,labels in hits.items():
            first,second=[{i for i in keep if (i,j) in labels} for j in (1,2)]
            d=[int(i in first)-int(i in second) for i in keep]
            scores[k]=dict(exposed=len(first),reliable=len(second),both=len(first&second),**r.compare(d))
        out[name]=dict(n=len(keep),**scores)
    return out,buf.getvalue()


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--repeat',action='store_true')
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    base=HERE/'repeat' if args.repeat else HERE
    other=q.g.HERE/'repeat' if args.repeat else q.g.HERE
    ids=q.g.g.REPEAT if args.repeat else q.g.g.IDS
    result,table=assay(base,other,ids)
    r.save(base/'results.json',result,args.write)
    r.save(base/'assessment.csv',table,args.write)
    print(result['all'])
