"""Score first disruptions without counting repeated probes as extra children."""
import argparse
from collections import namedtuple
import csv
from hashlib import sha256
import io
from itertools import groupby
import json
from pathlib import Path

from ..consequence import run as first
from . import descent

HERE = Path(__file__).resolve().parent
check, n, FOCUS = first.check, first.n, first.FOCUS
E = namedtuple('Edit', 'uid tick choice width start ordinary stale act alt lead gap vote replacement '
               'fifth alive lives child shadow births others ready balance intake harvest')
Counts = namedtuple('Counts','born acted decisions steps eligible unqueried merged ended '
                    'switched physical comparisons')
CUTS = (0,6,12,24,83)


def delay(e):
    return e.choice-1-e.start


def effect(e):
    if e.child:
        return 'actual_parent'
    if e.shadow:
        return 'copy_parent'
    return ''


def validate(e,first_id,born,end):
    check(first_id<=e.uid<first_id+born and 57600<e.tick-e.choice<e.tick<=end and
          0<e.width<=128 and 2<=e.start<e.choice and e.ordinary!=e.stale and
          min(e.ordinary,e.stale)>0,'input or timing')
    check(0<=e.act<7 and 0<=e.alt<7 and e.act!=e.alt and min(e.lead,e.gap)>=0 and
          (e.act==5 or not e.intake) and (e.alt==5 or not e.harvest),'score or intake')
    check(e.fifth in (0,1) and (not e.fifth or (min(e.lead,e.gap)>0 and
          e.width>=5 and 0 in (e.act,e.alt) and e.vote!=e.replacement)),'rest transfer')
    check(not (e.child and e.shadow) and e.alive in (0,1) and e.lives in (0,1) and
          (not e.child or (e.child>e.uid and e.alive and e.act==0 and e.ready>=60 and e.births>0))
          and (not e.shadow or (e.shadow>e.uid and e.lives and e.alt==0 and e.balance>=60 and
                                e.others>0)),'parenthood')


def split(raw,row,coverage):
    footer=raw.rsplit(b'\n',2)
    if len(footer)==2:
        body,tail=b'',footer[0]
    else:
        body,tail=footer[:2]
    tag,*values=tail.split()
    c=Counts(*map(int,values))
    check(tag==b'T' and all(v>=0 for v in c) and c.merged+c.ended+c.switched==c.eligible and
          c.physical<=c.switched<=c.comparisons and c.eligible+c.unqueried<=c.decisions,
          'probe census')
    check(all(coverage[k]==getattr(c,k) for k in ('born','acted','decisions','steps')),
          'first-use coverage')
    first_uid=257+int(row['births'])
    def reader():
        clock={}
        for line in io.BytesIO(body):
            e=E(*map(int,line.split()))
            validate(e,first_uid,c.born,57600+c.steps)
            check(clock.setdefault(e.uid,e.tick-e.choice)==e.tick-e.choice,'age drift')
            yield e
    return c,reader()


def score(data,scope,counters,witnesses):
    seed=str(data['seed'])
    nprobe=ncopy=0
    last_tick=0
    seen={}
    births=set()
    for (tick,uid),events in groupby(scope,key=lambda e:(e.tick,e.uid)):
        check(tick>=last_tick and tick>seen.get(uid,0),'repeated event')
        seen[uid]=last_tick=tick
        group=list(events)
        nprobe+=len(group)
        ncopy+=len({e.alt for e in group})
        check(all(a.start<b.start for a,b in zip(group,group[1:])), 'duplicate reading')
        check(len({(e.choice,e.width,e.act,e.lead,e.vote,e.child,e.alive,e.births,
                    e.ready,e.intake) for e in group})==1,'different physical control')
        check(len({(e.alt,e.shadow,e.lives,e.others,e.balance,e.harvest) for e in group})==
              len({e.alt for e in group}),'different payment for same action')
        if group[0].child:
            i=group[0].child-data['first_child']
            check(0<=i<len(data['donors']) and uid in (s//2 for s in data['donors'][i]),
                  'child donation')
        # A caller provides a separate counter for the focal world and
        # for the other archives pooled. Prefix all actor keys by seed.
        actor=(seed,uid)
        for e in group:
            counters['all_probes']+=1
            if not (e.lead and e.gap):
                counters['tied']+=1
        strict=[e for e in group if e.lead and e.gap]
        if not strict:
            continue
        for threshold in CUTS:
            hit=[e for e in strict if delay(e)>=threshold]
            if not hit:
                break
            metrics=counters[str(threshold)]
            groups={'changed':hit}
            for e in hit:
                side=effect(e)
                if side:
                    groups.setdefault(side,[]).append(e)
                    groups.setdefault(side+('_fifth' if e.fifth else '_other'),[]).append(e)
                    if threshold==6 and e.child:
                        births.add((e.uid,e.child))
                if e.alive!=e.lives:
                    groups.setdefault('actual_lives' if e.alive else 'copy_lives',[]).append(e)
            for key,rows in groups.items():
                stat=metrics.setdefault(key,dict(probes=0,events=0,actors=set(),children=set(),longest=0))
                stat['probes']+=len(rows)
                stat['events']+=1
                stat['actors'].add(actor)
                # Alternative children exist on distinct copies. Only
                # factual child IDs have a common namespace.
                if rows[0].child:
                    stat['children'].add((seed,rows[0].child))
                stat['longest']=max(stat['longest'],max(map(delay,rows)))
        # Retain a representative of every mechanism in each parent
        # event, choosing the longest strict delay of each type.
        for fifth in (0,1):
            rows=[e for e in strict if effect(e) and delay(e)>=6 and e.fifth==fifth]
            if rows:
                longest=max(rows,key=delay)
                witnesses.writerow([seed,len(rows),delay(longest),*longest])
    return nprobe,ncopy,births


def reset_events(ticks):
    digest=json.loads((HERE.parent/'activation/summary.json').read_bytes())['native']['births']
    check(sha256(ticks).hexdigest()==digest,'birth clock')
    data=json.loads(first.native.old.SOURCE.read_bytes())
    born=list(map(int,ticks.splitlines()))
    check(len(born)==len(data['donors']),'birth count')
    clock={}
    for i,(parents,tick) in enumerate(zip(data['donors'],born,strict=True)):
        for p in parents:
            check((p//2,tick) not in clock,'two children in a tick')
            clock[p//2,tick]=i+data['first_child']
    pairs=set()
    with (first.HERE/'pivotal.csv').open() as source:
        for record in csv.DictReader(source):
            e=first.EVENT(*(int(record[k]) for k in first.EVENT._fields))
            if int(record['seed'])==FOCUS and first.strict(e) and e.actual_parent:
                pairs.add((e.uid,clock[e.uid,e.tick]))
    check(len(pairs)==9,'reset parent count')
    return descent.trace(data,pairs)


def blank():
    return dict(all_probes=0,tied=0,**{str(k):{} for k in CUTS})


def collapse(tally):
    for k in CUTS:
        for value in tally[str(k)].values():
            value['actors']=len(value['actors'])
            value['children']=len(value['children'])
    return tally


def report(work,births):
    reference=json.loads((first.HERE/'summary.json').read_bytes())['archives']
    lives=io.StringIO()
    writer=csv.writer(lives,lineterminator='\n')
    writer.writerow(['seed','probes','delay',*E._fields])
    focal,others=blank(),blank()
    archives={}
    paths={}
    for row in n.d5.assignments():
        seed=int(row['seed'])
        name=str(seed)
        raw=first.paired(work,name+'.forks')
        c,events=split(raw,row,reference[name]['coverage'])
        data=json.loads((n.HERE/'data'/(name+'.json')).read_bytes())
        m,p,parents=score(data,events,focal if seed==FOCUS else others,writer)
        check((m,p)==(c.switched,c.physical),'different physical count')
        archives[name]=dict(coverage=c._asdict(),sha256=sha256(raw).hexdigest(),parents=len(parents))
        if parents:
            paths[name]=descent.trace(data,parents)
        del raw
        print(name,m,p,len(parents),flush=True)
    check(len(archives)==17,'archive count')
    output=dict(archives=archives,focus=collapse(focal),others=collapse(others),
                sources={m:(work/m/'sources').read_text().strip() for m in n.d5.MODES})
    traces=dict(stale=paths,reset=reset_events(births.read_bytes()))
    return dict(**{'parents.csv':lives.getvalue()},
                **{name+'.json':json.dumps(t,indent=2,sort_keys=True)+'\n'
                   for name,t in (('summary',output),('descent',traces))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--births',type=Path,required=True)
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    for name,value in report(args.work,args.births).items():
        if args.record:
            (HERE/name).write_text(value)
        check((HERE/name).read_bytes()==value.encode(),name+' drift')


if __name__=='__main__':
    main()
