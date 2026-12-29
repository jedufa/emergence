"""One vote per matched pool. Count whole input-output maps separately from genes."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import io
from .generate import HERE
from .. import order, report as q, equivalent as e
from ... import report as r, ledger as l, assay as a


def expressed(code):
    return code[:8]+''.join(str(int(v)&3) for v in code[8:])


def metrics(row,four):
    if not row['live']:
        return [0]*6
    convert = expressed if four else lambda z:z
    variants=set()
    count=0
    for z,weight in row['hist'].items():
        code=convert(z)
        variants.add(e.canonical(code,0))
        t=l.archive.machine(code, True)
        a.check(t==l.archive.machine(z,not four),'mask discrepancy')
        if any(a.gradient(t,k)==31 for k in a.SIGNS):
            count+=weight
    a.check(not four or all(len(model)<=4 for model in variants),'hidden states')
    draw=convert(row['draw'])
    return [row['live'],len(row['hist']),len(variants),count,int(count>0),int(bool(order.search(draw)))]


def assay(root,orig,ids):
    folder=root/'ledger'
    ref=q.warm(orig/'ledger')
    a.check(q.warm(folder)==ref,'different start')
    raw=l.read(folder,ids,rich=True,four=True)
    old=l.read(orig/'ledger',ids,rich=True)
    labels=['live','genotypes','behaviors','carriers','full','order']
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['pool','states',*labels])
    rows={}
    for i in ids:
        s=raw[i,1]
        t=old[i,1]
        a.check(s['initial']==t['initial'] and s['start']==t['start'] and s['high']==0,'split')
        for n,row in ((4,s),(8,t)):
            values=metrics(row,n==4)
            rows[i,n]=dict(zip(labels,values,strict=True),occupied=int(bool(row['live'])))
            w.writerow([i,n,*values])
    out=dict(assigned=len(ids),warm_sha256=ref,
             census_sha256=sha256(b''.join(
                 p.read_bytes() for p in sorted(folder.glob('*.txt')))).hexdigest())
    for name in ('all','mutual'):
        keep=[i for i in ids if name=='all' or all(rows[i,j]['live'] for j in (4,8))]
        scores={}
        for k in [*labels,'occupied']:
            z=[[rows[i,n][k] for i in keep] for n in (4,8)]
            d=[y-x for x,y in zip(*z,strict=True)]
            scores[k]=dict(four=sum(z[0]),eight=sum(z[1]),**r.compare(d))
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
