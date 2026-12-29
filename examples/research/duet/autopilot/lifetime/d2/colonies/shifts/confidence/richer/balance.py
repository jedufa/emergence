"""Audit next-tick values with each sign, life and pool given equal weight."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
import csv
import io
from statistics import mean
from . import opportunities as o, benefit as b
from .. import report as r, assay as a



def statistic(events):
    more = [e for e in events if e['streak']>1]
    one = [e for e in events if e['streak']==1]
    if not more or not one:
        return None

    def rates(rows):
        return [mean(int(x['cue']==x['next_paid']) for x in rows),
                mean(int(x['cue']==x['next_hidden']) for x in rows),
                mean(x['net']-x['alternative'] for x in rows)]
    x,y=rates(one),rates(more)
    return dict(one=x[0],strong=y[0],gap=y[0]-x[0],hidden_gap=y[1]-x[1],
                over_waiting=x[2]/2,over_switching=y[2]/2)


def aggregate(rows):
    return {k:mean(x[k] for x in rows) for k in rows[0]}


def summarize(events):
    pools = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for e in events:
        pools[e['pool']][e['life']][e['cue']].append(e)
    all_lives=[]
    entries={}
    for pool,cells in pools.items():
        lives=[]
        for cases in cells.values():
            values=[v for samples in cases.values() if (v:=statistic(samples)) is not None]
            if values:
                lives.append(aggregate(values))
        if lives:
            all_lives.extend(lives)
            entries[str(pool)] = dict(n=len(lives),**aggregate(lives))
    metrics = [{k:v for k,v in x.items() if k!='n'} for x in entries.values()]
    removed=[aggregate(metrics[:i]+metrics[i+1:]) for i in range(len(metrics))]
    return dict(eligible_lives=len(all_lives),eligible_pools=len(entries),by_pool=entries,
                equal_life=aggregate(all_lives),equal_pool=aggregate(metrics),
                positive_pools={k:sum(v[k]>0 for v in metrics)
                                for k in ('gap','hidden_gap','over_waiting','over_switching')},
                leave_one_pool_out={k:[min(v[k] for v in removed),max(v[k] for v in removed)]
                                    for k in metrics[0]})


def run(write=False,replay=False):
    combined=[]
    for repeat in (False,True):
        root = o.g.HERE/'repeat' if repeat else o.g.HERE
        path = root/'signed.csv'
        if replay:
            events=[]
            data=o.measure(repeat,export=events)
            r.save(root/'opportunities.json',data,False)
            out=io.StringIO()
            w=csv.DictWriter(out,fieldnames=events[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(events)
            r.save(path,out.getvalue(),write)
        with path.open() as f:
            events=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
        cases=Counter()
        groups=b.targets(repeat)
        for e in events:
            pool=e['pool']
            code=groups[pool][e['table']-1][1]
            t=a.archive.machine(code,True)
            k=e['cue']+1
            n=e['streak']
            a.check(1<=n<=6 and (e['state'],e['after'])==o.threshold(t,k,n),'state')
            a.check(e['counterfactual_state']==o.threshold(t,k,2 if n==1 else 1)[1],'swap')
            a.check(e['before']>10 and e['paid']==-e['cue'],'loss')
            gain=9 if e['next_cue']==e['next_paid'] else -10
            for field,pay in (('after','net'),('counterfactual_state','alternative')):
                take=t[e[field]][e['next_cue']+1][0]
                a.check(e[pay]==(gain if take else -1),'cost')
            a.check(e['net']!=e['alternative'],'opposite')
            cases[pool,e['life'],e['tick']]+=1
        a.check(max(cases.values())==1,'duplicate')
        combined.extend(events)
    result=summarize(combined)
    r.save(o.g.HERE/'balance.json',result,write)
    print(result['eligible_lives'],result['equal_life'],result['equal_pool'])


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--replay',action='store_true')
    args=cli.parse_args()
    run(args.write,args.replay)
