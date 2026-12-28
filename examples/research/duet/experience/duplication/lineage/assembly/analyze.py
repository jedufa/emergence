"""Independent analysis of the CPU assembly trace and the selected lineage."""
import argparse
from collections import Counter, namedtuple
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.lineage import inspect_fork as decoder

SITE=(0,10,19,22,31,33)
LOCI=(*SITE,*range(24,31))
DD=(-1,2,-1)
MIRROR=(1,-2,1)
LENGTH={decoder.length(i):i for i in range(7)}
TARGETS=(108217,114612,121792,122725,124145,126310,127625,131839,132141,
         135620,137468,140665,142426,143577,144429)
Birth=namedtuple('Birth','agent tick p0 d0 p1 d1 marked pre0 pre1 point0 point1 width0 width1 final0 final1')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(folder,name,header,rows):
    with (folder/name).open('x') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def nums(x):
    return ' '.join(map(str,x))


def site(s,i):
    return ord(s[i])-51 if i<len(s) else 0


def parent(r,a):
    return (r.p0,r.d0) if a==0 else (r.p1,r.d1)


def actual(r,a):
    return r.final1 if a else r.final0


def signs(x,y):
    return tuple(decoder.sign(site(x,i)+site(y,i)) for i in SITE)


def polynomial(x,y):
    if max(len(x),len(y))<36:
        return ()
    a,b,c,d,e,f=signs(x,y)
    return (d,a*e+b*f,a*c*f)


def direct(r):
    s=[site(r.final0,i)+site(r.final1,i) for i in range(24,31)]
    return len(set(s))>1


def decode(s):
    return LENGTH[len(s)],[ord(v)-51 for v in s]


def short(s):
    return nums(site(s,i) for i in LOCI)


def cleared(r):
    def edit(s,a):
        if not (r.marked>>a)&1:
            return s
        assert s[31]=='2'
        return s[:31]+'3'+s[32:]
    return edit(r.final0,0),edit(r.final1,1)


def path(births,u,a):
    while u>256:
        r=births[u]
        yield r,a
        u,a=parent(r,a)


def read_births(folder):
    births={}
    totals=Counter()
    dd=Counter()
    first={}
    with (folder/'frame.births.csv').open() as f:
        records=csv.reader(f)
        assert tuple(next(records))==Birth._fields
        for row in records:
            r=Birth(*map(int,row[:7]),*row[7:])
            assert r.agent not in births
            births[r.agent]=r
            mask=0
            parents=0
            for a,x,y,z,q in [(0,r.pre0,r.point0,r.width0,r.final0),
                              (1,r.pre1,r.point1,r.width1,r.final1)]:
                uid,d=parent(r,a)
                assert uid<r.agent
                if uid>256:
                    p=births[uid]
                    assert p.tick<r.tick and actual(p,d)==x
                    parents+=polynomial(p.final0,p.final1)==DD
                    if p.marked & (1<<d) and site(q,31)==-1:
                        mask|=1<<a
                else:
                    assert x==''
                assert len(y)==len(x) and abs(LENGTH[len(y)]-LENGTH[len(z)])<=1
                assert z==y[:len(z)]+'3'*max(0,len(z)-len(y))
                assert len(q)==len(z) and q[:len(y)]==z[:len(y)]
            if r.agent==114612:
                assert r.width1[31]=='3' and r.final1[31]=='2'
                mask|=2
            assert mask==r.marked
            totals['births']+=1
            if r.marked:
                totals['marked_births']+=1
                if direct(r):
                    first.setdefault('marked_direct_motor',r.agent)
            f=polynomial(r.final0,r.final1)
            if f==MIRROR:
                totals['opposite_second_difference']+=1
            if f!=DD:
                continue
            first.setdefault('second_difference',r.agent)
            totals['second_difference']+=1
            if r.marked:
                first.setdefault('marked_second_difference',r.agent)
                totals['marked_second_difference']+=1
            # Classify the last transition into this exact target at birth.
            # Pre is the pair assembled from the two donor strands alone.
            if polynomial(r.width0,r.width1)!=DD:
                route='copy'
            elif polynomial(r.point0,r.point1)!=DD:
                route='resize'
            elif polynomial(r.pre0,r.pre1)!=DD:
                route='point'
            else:
                route='pair_'+str(parents)+'_parents_with_formula'
            dd[(route,'marked' if r.marked else 'other')]+=1
            if route=='pair_0_parents_with_formula':
                first.setdefault('pair_combination',r.agent)
    assert len(births)==169248
    return births,totals,dd,first


def events(folder,births,out):
    log=read(folder/'frame.events.csv')
    log.sort(key=lambda r:(int(r['decision']),int(r['agent'])))
    keys=[k for k in log[0] if k.startswith('first_')]
    witnesses={}
    changed=Counter()
    seen=set()
    for event in log:
        uid=int(event['agent'])
        r=births[uid]
        assert r.marked and int(event['decision'])==r.tick+int(event['age'])+1
        hist=tuple(map(int,event['history'].split()))
        assert len(hist)==min(6,int(event['age']))
        for label,pair in [('live',(r.final0,r.final1)),('edited',cleared(r))]:
            net=decoder.express(*[decode(s) for s in pair])
            h,contrast=decoder.evaluate(net,hist)
            assert h==list(map(int,event[label+'_h'].split()))
            scores=list(map(int,event[label+'_scores'].split()))
            assert tuple(96*v for v in contrast)==tuple(v-scores[0] for v in scores)
            assert tuple(decoder.coefficients(net)[2][:3])==polynomial(*pair)
        for k in keys:
            if event[k]!='1':
                continue
            assert (uid,k) not in seen
            seen.add((uid,k))
            for cohort in ['marked']+(['marked_DD'] if polynomial(r.final0,r.final1)==DD else []):
                witnesses.setdefault((cohort,k),event)
                changed[(cohort,k)]+=1
    write(out,'first.csv',['cohort','criterion','agents_with_event','formula','formula_if_cleared',*log[0].keys()],
          [[cohort,k,changed[cohort,k],nums(polynomial(r.final0,r.final1)),nums(polynomial(*cleared(r))),
            *e.values()] for (cohort,k),e in witnesses.items()
           for r in [births[int(e['agent'])]]])
    assert witnesses['marked','first_choice']['decision']=='43403'
    assert witnesses['marked','first_choice']['agent']=='127625'
    return set(int(e['agent']) for e in witnesses.values())


def fork(folder,births,out):
    alive=read(folder/'frame.alive.csv')
    assert len(alive)==512
    census=Counter()
    origins=Counter()
    strand_count=Counter()
    marked_leaves=set()
    for agent in alive:
        u=int(agent['agent'])
        r=births[u]
        assert int(agent['marked'])==r.marked
        dd=polynomial(r.final0,r.final1)==DD
        census['formula_agents']+=dd
        census['marked_agents']+=bool(r.marked)
        census['marked_formula_agents']+=dd and bool(r.marked)
        for a in range(2):
            branch=list(path(births,u,a))
            if r.marked & (1<<a):
                marked_leaves.add((u,a))
            for p,b in branch:
                if p.tick<36000:
                    break
                strand_count[p.agent,b]+=1
            if dd:
                s=actual(r,a)
                for k in LOCI:
                    value=site(s,k)
                    if not value:
                        continue
                    for p,b in branch:
                        source=p.pre1 if b else p.pre0
                        if site(source,k)!=value:
                            stage='point' if site(p.point1 if b else p.point0,k)==value else 'copy'
                            origins[k,p.agent,p.tick,b,value,stage]+=1
                            break
                    else:
                        raise AssertionError('missing writer')
    ref=read(HERE.parent/'data/frame.marks.csv')
    assert marked_leaves=={(int(r['agent']),int(r['side'])) for r in ref if r['site']=='31'}
    assert census['formula_agents']==162 and census['marked_formula_agents']==161
    census['root_marks']=len(marked_leaves)
    write(out,'sources.csv',['site','writer','birth','strand','value','type','unchanged_alleles_in_formula_agents'],
          [[*key,count] for key,count in sorted(origins.items(),key=lambda x:(x[0][0],-x[1],x[0][1]))])
    return census,strand_count


def layers(births,targets,strand_count,out):
    header=['child','tick','strand','donor','side','marked','transmitted_to_fork',
            'pre','point','width','final','pre_formula','point_formula','width_formula','final_formula',
            'cleared_formula','final_input_signs','direct_contrast']
    body=[]
    for u in sorted(targets):
        r=births[u]
        for a in range(2):
            body.append([r.agent,r.tick,a,*parent(r,a),int(bool(r.marked & (1<<a))),strand_count[r.agent,a],
                         *[short(getattr(r,stage+str(a))) for stage in ('pre','point','width','final')],
                         *[nums(polynomial(getattr(r,stage+'0'),getattr(r,stage+'1')))
                           for stage in ('pre','point','width','final')],
                         nums(polynomial(*cleared(r))),nums(signs(r.final0,r.final1)),int(direct(r))])
    write(out,'stages.csv',header,body)
    routes=[]
    for u in sorted({127625,137468,144429}):
        for side in range(2):
            if not births[u].marked & (1<<side):
                continue
            steps=[]
            for r,a in path(births,u,side):
                assert r.marked & (1<<a)
                steps.append((r,a))
                if r.agent==114612:
                    break
            assert steps[-1][0].agent==114612 and steps[-1][1]==1
            if u==127625:
                assert len(steps)-1==28
            for hops,(r,a) in enumerate(reversed(steps)):
                routes.append([u,side,hops,r.agent,r.tick,a,*parent(r,a),short(actual(r,a)),
                               nums(polynomial(r.final0,r.final1)),strand_count[r.agent,a]])
    write(out,'strands.csv',['endpoint','end_side','transmissions','child','birth','side','donor','chosen',
                             'alleles','expressed_formula','transmitted_to_fork'],routes)


def summarize(folder,out):
    out.mkdir()
    with (folder/'receipt.csv').open() as f:
        for r in csv.DictReader(f):
            p=folder/r['file']
            assert p.stat().st_size==int(r['bytes'])
            assert sha256(p.read_bytes()).hexdigest()==r['sha256']
    births,totals,dd,first=read_births(folder)
    census,strand_count=fork(folder,births,out)
    witnesses=events(folder,births,out)
    layers(births,set(TARGETS)|set(first.values())|witnesses,strand_count,out)
    write(out,'routes.csv',['route','marked_births','other_births','total'],
          [[k,dd[k,'marked'],dd[k,'other'],dd[k,'marked']+dd[k,'other']]
           for k in sorted({x[0] for x in dd})])
    outcome={'births':dict(totals),'fork':dict(census),'first_child':first,
             'marked_decisions':{k:int(v) for k,v in read(folder/'frame.census.csv')[0].items()}}
    (out/'summary.json').write_text(json.dumps(outcome,indent=2,sort_keys=True)+'\n')
    (out/'receipt.csv').write_bytes((folder/'receipt.csv').read_bytes())
    print(json.dumps(outcome,indent=2,sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    summarize(a.folder,a.out)
