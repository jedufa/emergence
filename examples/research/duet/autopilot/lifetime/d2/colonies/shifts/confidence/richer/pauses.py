"""Insert physically empty ticks before the diagnostic event. See PAUSES.md."""
import argparse
import collections
import csv
import io
import json
from . import benefit as b, order
from .. import assay as a, report as r


def delay(table, pair, energy, cue):
    out=[]
    for gap in range(6):
        x,y=pair
        if gap:
            if any(table[z][1][0] for z in pair):
                out.extend(['gather_blank']*(6-gap))
                break
            energy-=1
            pair=[table[z][1][1] for z in pair]
            x,y=pair
        if x==y:
            state='merged'
        elif energy<=20:
            state='energy'
        elif any(a.select(table,z)!=cue for z in pair):
            state='preference'
        else:
            outcomes=tuple(a.fork(table,z,cue,energy) for z in pair)
            state='pass' if outcomes==('tolerate','switch') else '/'.join(outcomes)
        out.append(state)
    a.check(len(out)==6 and out[0]=='pass','original witness failed')
    return out


def describe(rows):
    by_pool=collections.defaultdict(list)
    for pool,rec in rows:
        by_pool[pool].append(rec)
    upper=[max(group,key=continuous) for group in by_pool.values()]
    return dict(records=len(rows),pools=len(upper),
                exact=[sum(rec[i]=='pass' for _,rec in rows) for i in range(6)],
                continuous=[sum(continuous(rec)>i for _,rec in rows) for i in range(6)],
                any_in_pool=[sum(continuous(rec)>i for rec in upper) for i in range(6)],
                first_failure=dict(collections.Counter(
                    next((f'{i}-{v}' for i,v in enumerate(rec) if v!='pass'),'none')
                    for _,rec in rows)))


def continuous(rec):
    return next((i for i,v in enumerate(rec) if v!='pass'),len(rec))


def survey():
    data=io.StringIO()
    writer=csv.writer(data,lineterminator='\n')
    writer.writerow(['pool','code','occupants','representative','sign','before_energy',
                     'strong','weak',*(f'gap{i}' for i in range(6))])
    index=json.loads((b.q.g.HERE/'ancestry-12000095.json').read_text())
    all_rows=[]
    representatives=[]
    example=None
    for repeat in (False,True):
        for pool,group in b.targets(repeat).items():
            for n,(neg,code) in enumerate(group):
                witness=order.search(code)
                if witness:
                    rec=delay(a.archive.machine(code,True),witness['states'],
                              witness['energy'],witness['sign']+1)
                    fields=[witness[k] for k in ('sign','energy','strong','weak')]
                else:
                    rec=['no_witness']*6
                    fields=['']*4
                if pool==12000095 and code==index['ancestry']['code']:
                    a.check(witness==index['controlled'],'natural history mismatch')
                    example=rec
                all_rows.append((pool,rec))
                if n==0:
                    representatives.append((pool,rec))
                writer.writerow([pool,code,-neg,int(n==0),*fields,*rec])
    a.check(example is not None,'missing example')
    return dict(all=describe(all_rows),representatives=describe(representatives),
                example=example),data.getvalue()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    summary,rows=survey()
    r.save(b.q.g.HERE/'pauses.csv',rows,args.write)
    r.save(b.q.g.HERE/'pauses.json',summary,args.write)
    print(summary)
