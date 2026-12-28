"""Recount the retained observations, or regenerate them from the two raw traces."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import csv
import sys

if __package__:
    from . import run, access
else:
    import run, access
from examples.research.duet.experience.duplication.lineage.routes import analyze as routes

need=run.require
HERE=run.HERE
DATA=HERE/'data'
ROUTES=HERE.parent/'routes/data'
STOPS=(64,256,512,1024,14400)
CLASSES=('change','second','other','absent')
METRICS=('decisions clipped nonzero new_scores different factual_gather factual_rest other wins losses '
         'credit regret same_site simple positive_alone negative_alone both neither repeat_changed '
         'good_gather bad_gather good_rest bad_rest').split()


def read(path):
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            need(None not in row and None not in row.values(),'incomplete '+path.name)
            yield {k:int(v) if v.removeprefix('-').isdigit() else v for k,v in row.items()}


def code(pair):
    if max(s[0] for s in pair)<3:
        return 'absent'
    p=routes.polynomial(*pair)
    return {(0,1,-1):'change',(-1,2,-1):'second'}.get(p,'other')


def vector(s):
    v=tuple(map(int,s.split()))
    need(len(v)==7 and routes.encoded(v)==s,'bad vector')
    return v


def window(step):
    return next(s for s in STOPS if s>=step)


def encode(rows):
    header=list(rows[0])
    need(all(list(r)==header for r in rows),'ambiguous output schema')
    return run.w.a.encode(header,[r.values() for r in rows])


def values(c):
    return {k:c[k] for k in METRICS}


def check_count(r):
    n=r['decisions']
    need(min(values(r).values())>=0,'negative count')
    need(r['different']==r['factual_gather']+r['factual_rest']+r['other'],'action accounting')
    need(r['different']<=r['new_scores']<=r['nonzero']<=n,'removal accounting')
    need(r['good_rest']+r['bad_rest']==r['factual_rest'] and
         r['good_gather']+r['bad_gather']==r['factual_gather'],'hazard accounting')
    need(r['wins']+r['losses']<=r['factual_gather']+r['factual_rest'],'gains')
    need(r['wins']<=r['credit']<=8*r['wins'] and
         r['losses']<=r['regret']<=8*r['losses'],'energy bounds')
    need(r['simple']==sum(r[k] for k in ('positive_alone','negative_alone','both','neither'))
         and r['simple']<=r['same_site']<=n,'paired accounting')
    need(r['repeat_changed']<=n and r['clipped']<=n,'readout bounds')


def link(row,people):
    out={'step':row['step'],'child':row['agent'],'group':row['group'],'motor':row['motor']}
    for k in 'ab':
        parent=people[row['parent_'+k]]
        out.update({k:parent['agent'],k+'_group':parent['group'],k+'_strand':row['strand_'+k],
                    k+'_0':routes.encoded(parent['pair'][0]),k+'_1':routes.encoded(parent['pair'][1])})
    return out


def genealogy(folder,windows):
    # Reconstruct the physical pairing from parent identity and strand choices,
    # independently of the C++ polynomial or marks. Every profile comes from
    # the previous fork census. Check all four alternatives at all births.
    start={r['agent']:r for r in read(ROUTES/'fork.csv')}
    exits={r['agent']:r for r in read(folder/'frame.exits')}
    need(len(exits)==512+39812 and sum(1-e['dead'] for e in exits.values())==480,'exits')
    seen={}
    births=Counter()
    opportunities=Counter()
    totals=Counter()
    live={}
    links=[]
    focal=[]
    for r in read(folder/'frame.entrants'):
        uid,slot,born=r['agent'],r['slot'],r['step']
        need(uid not in seen and 0<=slot<512 and 0<=born<=14400,'entry identity')
        if born==0:
            s=start[uid]
            need(slot==s['slot'] and slot not in live,'fork alignment')
            pair=(routes.decode(s['left']),routes.decode(s['right']))
        else:
            need(r['age']==0 and seen[live[slot]]['last']<=born and
                 seen[live[slot]]['dead']==1,'slot reused while alive')
            parents=[seen[r['parent_'+k]] for k in 'ab']
            need(parents[0]['agent']!=parents[1]['agent'] and all(
                p['step']<born<=p['last'] and not (p['last']==born and p['dead'])
                for p in parents),'parent timing')
            pair=tuple(p['pair'][r['strand_'+k]] for k,p in zip('ab',parents))
            births[tuple(sorted(pair))]+=1
            for alt in product(*(p['pair'] for p in parents)):
                opportunities[tuple(sorted(alt))]+=1
            if 'change' in (r['group'],parents[0]['group'],parents[1]['group']):
                links.append(link(r,seen))
        need(code(pair)==r['group'],'polynomial disagreement')
        motor=vector(r['motor'])
        need(motor[0]==sum(z[7] for z in pair) and motor[5]==sum(z[8] for z in pair),'weights')
        r.update(exits[uid])
        need(born<=r['last']<=14400 and (r['dead'] or r['last']==14400),'exit step')
        if r['group']=='change':
            focal.append(dict(**r,left=routes.encoded(pair[0]),right=routes.encoded(pair[1])))
        r['pair']=pair
        live[slot]=uid
        seen[uid]=r
        # Independently integrate residence across every age and clock boundary.
        for end in STOPS:
            left=max(born,next(s for s in reversed((0,*STOPS)) if s<end))
            right=min(r['last'],end)
            if right<=left:
                continue
            immature=max(0,min(right,born+3-r['age'])-left)
            for mature,n in enumerate((immature,right-left-immature)):
                totals[end,int(born>0),mature,r['group']]+=n
    need(set(seen)==set(exits) and len(live)==512,'missing cohort')
    need(len(focal)==35 and sum(r['step']==0 for r in focal)==14,'focal census')
    for s in read(ROUTES/'births.csv'):
        p=routes.decode(s['left']),routes.decode(s['right'])
        need(births.pop(p,0)==s['realized'] and opportunities.pop(p,0)==s['available'],
             'offspring histogram')
    need(not births and not opportunities,'unexpected offspring profiles')
    for r in windows:
        if r['through']:
            key=tuple(r[k] for k in ('through','newborn_cohort','mature','group'))
            need(totals[key]==r['decisions'],'age and cohort integration')
    return focal,links,seen


def check_links(focal,links):
    children=defaultdict(Counter)
    changes=set()
    seen=set()
    for r in links:
        need(r['child'] not in seen,'duplicate offspring')
        seen.add(r['child'])
        pairs={}
        for k in 'ab':
            p=tuple(routes.decode(r[k+'_'+str(i)]) for i in [0,1])
            need(r[k+'_group']==code(p) and r[k+'_strand'] in (0,1),'parent profile')
            pairs[k]=p
            parent=r[k]
            if parent in focal:
                a=focal[parent]
                need(r[k+'_group']=='change' and a['step']<r['step']<=a['last'],'focal lifetime')
                need(matches(a,p),'focal profile')
                children[parent][r['group']]+=1
            else:
                need(r[k+'_group']!='change','missing parent')
        child=tuple(pairs[k][r[k+'_strand']] for k in 'ab')
        need(code(child)==r['group'],'child expression')
        if r['group']=='change':
            a=focal[r['child']]
            changes.add(r['child'])
            need(a['step']==r['step'] and matches(a,child) and a['motor']==r['motor'],'focal newborn')
            for k in 'ab':
                need(r[k]==a['parent_'+k] and r[k+'_strand']==a['strand_'+k],'focal inheritance')
        else:
            need(r['a'] in focal or r['b'] in focal,'unrelated birth')
    need(changes=={k for k,r in focal.items() if r['step']},'missing newborn')
    return children


def matches(r,pair):
    return tuple(map(routes.encoded,pair))==(r['left'],r['right'])


def sat(n):
    return min(1023,max(-1023,n))


def observation(r,agent):
    """Derive the direct readout and all alternatives from a retained score vector."""
    pair=(routes.decode(agent['left']),routes.decode(agent['right']))
    x,y,v,t,u,w=map(routes.sign,routes.sums(*pair))
    a,b,c=(r[k] for k in ('A','B','C'))
    motor=vector(agent['motor'])
    off=vector(r['base'])
    age=r['age']
    need(all((1<=q<=32767 if age>=lag else q==0) for lag,q in enumerate([a,b,c],1)),
         'reading history')
    # Evaluate the physical third row in three synchronous steps from rest.
    def hidden(prior):
        p=q=0
        for energy in (prior,b,a):
            p,q,z=sat(x*energy),sat(y*energy+v*p),sat(t*energy+u*p+w*q)
        return z
    def choose(value):
        return max(range(7),key=lambda j:off[j]+96*motor[j]*routes.sign(value))
    need(hidden(c)==r['hidden']==b-c,'clipped or mismatched B-C value')
    actual,removed=choose(r['hidden']),choose(0)
    repeat=choose(hidden(b)) if age>=3 else actual
    need((actual,removed,repeat)==(r['actual'],r['removed'],r['repeat']),'private winner')
    same=r['same_site']
    potential=r['potential']
    bad=r['bad']
    need(same in (0,1) and bad in (0,1) and -7<=potential<=7 and
         (not potential or (potential<0)==bad),'harvest')
    prior,fee=r['earlier'],r['fee']
    need(0<=fee<=1 and -7<=prior<=7 and (age>=3 or not (same or prior or fee)),'past harvest')
    cost=1+fee
    low,high=b+cost-abs(prior),b+cost+abs(prior)
    eligible=same and abs(prior)>cost and c+prior-cost==b and 1<=low and high<=1023
    plus,minus=(choose(hidden(low)),choose(hidden(high))) if eligible else (-1,-1)
    need((plus,minus)==(r['positive'],r['negative']),'paired probe')
    count=Counter(decisions=1,nonzero=int(b!=c),new_scores=int(b!=c),same_site=same,
                  repeat_changed=int(actual!=repeat))
    if eligible:
        need((plus if prior>0 else minus)==actual,'factual member of pair')
        count['simple']=1
        count[{(1,0):'positive_alone',(0,1):'negative_alone',
               (1,1):'both',(0,0):'neither'}[plus==5,minus==5]]=1
    if actual!=removed:
        count['different']=1
        if {actual,removed}=={0,5}:
            kind='gather' if actual==5 else 'rest'
            count['factual_'+kind]=1
            count[('bad_' if bad else 'good_')+kind]=1
            net=(1 if actual==5 else -1)*(potential-1)
            count.update(wins=int(net>0),losses=int(net<0),credit=max(0,net),regret=max(0,-net))
        else:
            count['other']=1
    return count


def patterns(rows,focal,full):
    # Compress only after recomputing every original decision. Keep the
    # earliest score vector within each tally key and the final occurrence.
    by_case={}
    previous={}
    strata=defaultdict(Counter)
    for r in rows:
        uid=r['agent']
        a=focal[uid]
        m=int(r['age']>=3)
        need(r['age']==a['age']+r['step']-a['step']-1,'age offset')
        if full:
            last=previous.get(uid)
            need(r['step']==(last['step'] if last else a['step'])+1,'missing decision')
            if last:
                need((r['B'],r['C'])==(last['A'],last['B']),'lag continuity')
            previous[uid]=r
        c=observation(r,a)
        if m and full:
            strata[r['step'],int(a['step']>0),a['motor']].update(c)
        key=(uid,window(r['step']),m,routes.sign(r['hidden']),r['actual'],r['removed'],
             r['repeat'],r['same_site'],r['positive'],r['negative'])
        if {r['actual'],r['removed']}=={0,5}:
            key+=(r['potential'],r['bad'])
        if not full:
            need(key not in by_case,'repeated tally cell')
            by_case[key]=r
        elif key in by_case:
            by_case[key]['last']=r['step']
            by_case[key]['count']+=1
        else:
            by_case[key]=dict(r,last=r['step'],count=1)
    if full:
        need(all(previous[k]['step']==a['last'] for k,a in focal.items()),'incomplete focal lives')
    return list(by_case.values()),strata


def summarize(agents,links,rows,windows):
    focal={r['agent']:r for r in agents}
    need(len(focal)==len(agents)==35 and sum(a['step']==0 for a in agents)==14,'focal members')
    forks={r['agent']:r for r in read(ROUTES/'fork.csv')}
    for k,a in focal.items():
        pair=tuple(routes.decode(a[s]) for s in ('left','right'))
        weights=vector(a['motor'])
        need(code(pair)==a['group']=='change' and
             weights[5]-weights[0]==routes.vote(*pair)>0,'focal eligibility')
        if not a['step']:
            old=forks[k]
            need(a['slot']==old['slot'] and matches(old,pair),'fork genotype')
    children=check_links(focal,links)
    grouped=defaultdict(Counter)
    totals=defaultdict(Counter)
    changed=defaultdict(list)
    for r in rows:
        uid=r['agent']
        a=focal[uid]
        start,end,n=r['step'],r['last'],r['count']
        need(a['step']<start<=end<=a['last'] and 0<n<=end-start+1 and
             window(start)==window(end) and (r['age']>=3)==(r['age']+end-start>=3),'context span')
        mature=int(r['age']>=3)
        t=observation(r,a)
        if t['different']:
            changed[uid].extend([start,end])
        t['mature']=mature
        t['mature_changed']=mature*t['different']
        t['mature_positive']=t['mature_changed']*(r['hidden']>0)
        t['mature_negative']=t['mature_changed']*(r['hidden']<0)
        t['mature_net']=mature*(t['credit']-t['regret'])
        scaled={k:v*n for k,v in t.items()}
        totals[uid].update(scaled)
        grouped[window(start),int(bool(a['step'])),mature].update(scaled)
    for w in windows:
        if w['group']=='change':
            key=tuple(w[k] for k in ('through','newborn_cohort','mature'))
            need(values(grouped[key])==values(w),'all focal observations vs window counts')
    out=[]
    for a in agents:
        k=a['agent']
        t=totals[k]
        need(t['decisions']==a['last']-a['step'] and
             t['mature']==max(0,t['decisions']-max(0,3-a['age'])),'individual exposure')
        out.append(dict(a,decisions=t['decisions'],mature=t['mature'],different=t['different'],
                        mature_changed=t['mature_changed'],mature_positive=t['mature_positive'],
                        mature_negative=t['mature_negative'],first_change=min(changed[k],default=0),
                        last_change=max(changed[k],default=0),gather=t['factual_gather'],
                        rest=t['factual_rest'],other=t['other'],net=t['credit']-t['regret'],
                        mature_net=t['mature_net'],paired=t['simple'],positive_only=t['positive_alone'],
                        negative_only=t['negative_alone'],
                        **{'child_'+g:children[k][g] for g in CLASSES}))
    return out


def match(rows,strata):
    data=defaultdict(dict)
    for r in rows:
        k=r['step'],r['newborn_cohort'],r['motor']
        need(r['group'] not in data[k] and r['group']!='absent','match key')
        data[k][r['group']]=values(r)
        check_count(r)
    need(data.keys()==strata.keys(),'missing match cells')
    emit=defaultdict(Counter)
    times=defaultdict(set)
    for k,bucket in data.items():
        need(bucket['change']==values(strata[k]),'match stratum reconstruction')
        for peer in ('second','other'):
            if peer in bucket:
                for group in ('change',peer):
                    sig=window(k[0]),k[1],peer,group
                    emit[sig].update(bucket[group])
                    emit[sig]['cells']+=1
                    times[sig].add(k[0])
    return [dict(through=s[0],newborn_cohort=s[1],peer=s[2],group=s[3],ticks=len(times[s]),
                 cells=emit[s]['cells'],**values(emit[s])) for s in sorted(emit)]


def validate_windows(windows,matched):
    order=list(product(STOPS,(0,1),(0,1),CLASSES))
    need([(r['through'],r['newborn_cohort'],r['mature'],r['group']) for r in windows]==
         [*order,(0,0,1,'control')],'window design')
    for r in windows+matched:
        check_count(r)
    need(sum(r['decisions'] for r in windows[:-1])==6011141,'exposure accounting')
    by_key=dict(zip(order,windows[:-1],strict=True))
    for k,r in by_key.items():
        if k[3]=='absent':
            need(not (r['different'] or r['nonzero'] or r['repeat_changed']),'absent row')
        if not k[2]:
            need(not (r['simple'] or r['repeat_changed']),'premature history')
    control=windows[-1]
    # The original study sampled a narrower marked subgroup every 19 ticks.
    for file in ('audit','probe'):
        lines=read(HERE.parent/'function/data'/(file+'.csv'))
        prior=next(r for r in lines if r['field']==run.SEED and r.get('arm','direct_zero')=='direct_zero')
        need(control['decisions']==prior['samples'] and
             all(control[k]==prior[k] for k in METRICS if k in prior),'marked-carrier cross-check')
    keys={}
    for m in matched:
        peer,g=m['peer'],m['group']
        key=(m['through'],m['newborn_cohort'],peer)
        need(g in ('change',peer) and peer in ('second','other') and
             0<m['ticks']<=m['cells']<=m['decisions'],'matching strata')
        need(all(m[c]<=by_key[key[0],key[1],1,g][c] for c in METRICS),'excess matched exposure')
        bucket=keys.setdefault(key,{})
        need(g not in bucket,'duplicate match')
        bucket[g]=m['cells'],m['ticks']
    need(all(len(v)==2 and len(set(v.values()))==1 for v in keys.values()),'unpaired match')


def export(root):
    main,alt=(root/m for m in ('main','alt'))
    raw=run.check(main)
    need(raw==run.check(alt),'paired raw file mismatch')
    windows=list(read(main/'frame.windows'))
    focal,links,people=genealogy(main,windows)
    contexts,strata=patterns(read(main/'frame.focal'),{r['agent']:r for r in focal},True)
    matched=match(read(main/'frame.matched'),strata)
    validate_windows(windows,matched)
    agents=summarize(focal,links,contexts,windows)
    tables={'agents.csv':agents,'families.csv':links,'contexts.csv':contexts,
            'windows.csv':windows,'matched.csv':matched}
    tables.update(access.export(people,link))
    access.check(tables,agents,links)
    result={name:encode(rows) for name,rows in tables.items()}
    manifest=[dict(source='both',name=f,sha256=raw[f]) for f in run.FILES]
    manifest.extend(dict(source='table',name=name,sha256=sha256(data).hexdigest())
                    for name,data in result.items())
    result['receipts.csv']=encode(manifest)
    return result


def verify(data):
    tables=['agents.csv','families.csv','contexts.csv','windows.csv','matched.csv']
    tables.extend(['profiles.csv','access.csv','other_matings.csv'])
    receipts=list(read(data/'receipts.csv'))
    need([r['name'] for r in receipts]==run.FILES+tables,'receipt list')
    history=run.w.reference()[run.SEED,run.RULE]
    for r in receipts:
        name,d=r['name'],r['sha256']
        need(len(d)==64 and int(d,16)>=0,'hash format')
        if name in tables:
            need(r['source']=='table' and run.digest(data/name)==d,'table drift '+name)
        else:
            need(r['source']=='both','builds')
            if name in ['frame'+s for s in run.SUFFIXES]+['frame.check']:
                label=run.w.r.LABELS[run.SUFFIXES.index(name[5:])] if name!='frame.check' else 'normal'
                need(history[label+'_sha256']==d,'archived state')
    records={t:list(read(data/t)) for t in tables}
    agents,links,contexts,windows,matched=(records[t] for t in tables[:5])
    access.check(records,agents,links)
    validate_windows(windows,matched)
    patterns(contexts,{a['agent']:a for a in agents},False)
    need(summarize(agents,links,contexts,windows)==agents,'focal recount')
    for mature in (0,1):
        t=Counter()
        for r in windows:
            if r['group']=='change' and r['mature']==mature:
                t.update(values(r))
        print('Mature' if mature else 'Warm-up',dict(t))
    print('Focal agents',len(agents),'ever changed',sum(r['different']>0 for r in agents),
          'mature change',sum(r['mature_changed']>0 for r in agents),
          'last action',max(r['last'] for r in agents),'last change',max(r['last_change'] for r in agents))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,help='pair of existing raw builds from run.py')
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--record',action='store_true',help='create a new data directory from raw builds')
    a=p.parse_args()
    if a.record and not a.inputs:
        p.error('--record requires --inputs')
    if a.inputs:
        bodies=export(a.inputs)
        if a.record:
            a.data.mkdir()
            for name,b in bodies.items():
                with (a.data/name).open('xb') as f:
                    f.write(b)
        for name,b in bodies.items():
            need(b==(a.data/name).read_bytes(),'regeneration drift '+name)
        print('Both CPU builds and all raw controls agree.')
    verify(a.data)
