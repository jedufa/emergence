"""CPU-only withdrawal, restoration and cohort accounting."""
import argparse
from pathlib import Path

if __package__:
    from . import run as first
else:
    import run as first
HERE, FIELDS, ENDPOINTS = first.HERE, first.FIELDS, first.ENDPOINTS
table, w = first.table, first.w

OPERATIONS=['intact','erase_direct','off_1','off_16','off_64','off_256','off_512',
            'after_256','after_2048','after_7200']
BOUNDARIES=[1,16,64,128,256,384,512,768,1024,1536,2048,4096,7200,8192,14400]
HEADER=['field','arm',*ENDPOINTS,'blocked_ticks','changed_scores','final_targets',
        'sustained_half','sustained_nine_tenths','sustained_all','sha256']
FLOW=['field','arm','begin','end','start_population','start_targets','population','targets',
      'original','original_targets','births','new_targets','deaths','dead_targets','target_parents',
      'pair0','pair1','pair2','child0','child1','child2','changed_scores']


def customize(cu,level,directory,alternate):
    first.extend(cu,level,directory,alternate,'pulse','count')


def blocked(arm,ticks):
    if arm=='intact':
        return 0
    if arm=='erase_direct':
        return ticks
    kind,n=arm.split('_')
    return min(ticks,int(n)) if kind=='off' else max(ticks-int(n),0)


def verify(result,flows,stage):
    prior={(r['field'],r['arm']):r for r in table(stage/'results.csv')}
    w.require(len(result)==len(FIELDS)*len(OPERATIONS),'coverage')
    pos=0
    for i,field in enumerate(map(str,FIELDS)):
        for j,op in enumerate(OPERATIONS):
            r=result[i*len(OPERATIONS)+j]
            w.require((r['field'],r['arm'])==(field,op),'case drift')
            a,t,d,b,p,x=map(int,(r[k] for k in ENDPOINTS))
            w.require(0<=a<=512 and 1<=t<=14400 and (not a or t==14400)
                      and t<=d<=512*t and 0<=b<=d and 0<=p<=d and x==0,'native outcome')
            w.require(int(r['blocked_ticks'])==blocked(op,t),'pulse timing')
            w.require(int(r['changed_scores'])<=d and int(r['final_targets'])<=a,'counts')
            w.require(w.a.DIGEST.fullmatch(r['sha256']),'digest')
            if op in ('intact','erase_direct'):
                prev=prior[field,op]
                w.require(all(r[k]==prev[k] for k in set(r)&set(prev)),'Stage 1 control drift')
            milestones=[int(r[k]) for k in ('sustained_half','sustained_nine_tenths','sustained_all')]
            if not a:
                w.require(milestones==[0,0,0],'extinction cannot sustain a fraction')
            else:
                checks=[2*int(r['final_targets'])>=a,10*int(r['final_targets'])>=9*a,
                        int(r['final_targets'])==a]
                w.require([bool(k) for k in milestones]==checks and max(milestones)<=t,
                          'sustained milestone drift')
            prev_pop,prev_target,prev_tick,prev_original,prev_founders=512,137,0,512,137
            births=scores=0
            for boundary in [k for k in BOUNDARIES if k<t]+[t]:
                v=flows[pos]
                pos+=1
                w.require((v['field'],v['arm'])==(field,op),'flow identity')
                q={k:int(v[k]) for k in FLOW[2:]}
                w.require(q['begin']==prev_tick and q['end']==boundary,'window identity')
                w.require((q['start_population'],q['start_targets'])==(prev_pop,prev_target),
                          'flow opening')
                w.require(prev_pop+q['births']-q['deaths']==q['population'] and
                          prev_target+q['new_targets']-q['dead_targets']==q['targets'],
                          'population or target flow')
                w.require(0<=q['original']<=prev_original and
                          0<=q['original_targets']<=min(prev_founders,q['original']),
                          'founder survival')
                w.require(q['pair0']+q['pair1']+q['pair2']==q['births'] and
                          q['child0']+q['child1']+q['child2']==q['new_targets'] and
                          q['pair1']+2*q['pair2']==q['target_parents'] and
                          all(q['child'+u]<=q['pair'+u] for u in '012'),'birth accounting')
                if blocked(op,boundary)==blocked(op,prev_tick):
                    w.require(q['changed_scores']==0,'score intervention outside window')
                prev_pop,prev_target,prev_tick=q['population'],q['targets'],q['end']
                prev_original,prev_founders=q['original'],q['original_targets']
                births+=q['births']
                scores+=q['changed_scores']
            w.require((prev_pop,prev_target,births,scores)==
                      (a,int(r['final_targets']),b,int(r['changed_scores'])),'terminal flow')
    w.require(pos==len(flows),'extra rows')


def simulate(out,mode):
    rows,digest=first.execute(out,mode,customize,'pulse study')
    export(out,rows,digest)


def export(out,rows,digest):
    results=[]
    flows=[]
    for kind,field,op,*values in rows:
        arm=OPERATIONS[int(op)]
        if kind=='result':
            name='.'+field+'.'+op
            results.append([field,arm,*values,digest(name)])
        else:
            w.require(kind=='flows','unknown output')
            flows.append([field,arm,*values])
    (out/'pulse.csv').write_bytes(w.a.encode(HEADER,results))
    (out/'flows.csv').write_bytes(w.a.encode(FLOW,flows))


def check(folder,stage):
    result=table(folder/'pulse.csv')
    flows=table(folder/'flows.csv')
    verify(result,flows,stage)
    for op in OPERATIONS:
        members=[r for r in result if r['arm']==op]
        print(op,'surviving fields',sum(int(r['active'])>0 for r in members),
              'final counts',[int(r['active']) for r in members])
    print('Exact endpoint, timing, population, target and founder-cohort checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',choices=['main','alt'])
    p.add_argument('--folder',type=Path,default=HERE/'data')
    p.add_argument('--stage',type=Path,default=HERE/'data')
    a=p.parse_args()
    if a.replay:
        simulate(a.folder,a.replay)
    check(a.folder,a.stage)
