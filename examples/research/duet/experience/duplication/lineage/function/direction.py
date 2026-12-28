"""CPU-only earlier-change, timing and matched harvest-response controls."""
import argparse
from pathlib import Path

if __package__:
    from . import run as first
else:
    import run as first
HERE, FIELDS, ENDPOINTS = first.HERE, first.FIELDS, first.ENDPOINTS
table, w = first.table, first.w

OPERATIONS=['intact','ternary','positive_binary','negative_binary','positive_only','negative_only',
            'direct_ternary','direct_positive_binary','direct_negative_binary',
            'lag1','lag2','lag3','lag4','lag5']
HEADER=['field','arm',*ENDPOINTS,'target_decisions','mature_decisions','eligible_changes',
        'changed_signs','changed_scores','source_ties','final_targets','sha256','shadow_sha256']
PROBE=['field','samples','same_site','simple','positive_alone','negative_alone','both','neither',
       *[stem+'_'+k for stem in ('matched','older')
         for k in ('switches','factual','opposite','expected_times_four')]]


def customize(cu,level,directory,alternate):
    first.extend(cu,level,directory,alternate,'direction','operation_count')


def verify(result,probe,stage):
    prior={(r['field'],r['arm']):r for r in table(stage/'results.csv')}
    prior_audit={(r['field'],r['arm']):r for r in table(stage/'audit.csv')}
    w.require(len(result)==len(FIELDS)*len(OPERATIONS) and len(probe)==len(FIELDS),'coverage')
    for i,field in enumerate(map(str,FIELDS)):
        for j,op in enumerate(OPERATIONS):
            r=result[i*len(OPERATIONS)+j]
            w.require((r['field'],r['arm'])==(field,op),'case drift')
            a,t,d,b,p,x=map(int,(r[k] for k in ENDPOINTS))
            w.require(0<=a<=512 and 1<=t<=14400 and (not a or t==14400)
                      and t<=d<=512*t and 0<=b<=d and 0<=p<=d and x==0,'native outcome')
            w.require(0<=int(r['changed_scores'])<=int(r['eligible_changes'])<=int(r['mature_decisions'])
                      <=int(r['target_decisions'])<=d,'eligibility')
            w.require(0<=int(r['source_ties'])<=int(r['eligible_changes'])
                      and 0<=int(r['changed_signs'])<=int(r['eligible_changes'])
                      and 0<=int(r['final_targets'])<=a,'cohort')
            w.require(all(w.a.DIGEST.fullmatch(r[k]) for k in ['sha256','shadow_sha256']),
                      'endpoint digest')
            if op in ('intact','direct_ternary'):
                arm='intact' if op=='intact' else 'direct_previous'
                prev=prior[field,arm]
                w.require(all(r[k]==prev[k] for k in set(r)&set(prev) if k!='arm'),
                          'repeat of Stage 1 drifted')
        q=probe[i]
        w.require(q['field']==field and 0<=int(q['simple'])<=int(q['same_site'])<=int(q['samples']),
                  'probe coverage')
        w.require(sum(int(q[k]) for k in ('positive_alone','negative_alone','both','neither'))
                  ==int(q['simple']),'probe partition')
        for stem,arm in [('matched','matched_rotate'),('older','direct_previous')]:
            r=prior_audit[field,arm]
            w.require(q['samples']==r['samples'] and
                      int(q[stem+'_switches'])==int(r['factual_gather'])+int(r['factual_rest'])
                      and int(q[stem+'_factual'])==int(r['credit'])-int(r['regret']),
                      'private harvest repeat drift')


def simulate(out,mode):
    rows,digest=first.execute(out,mode,customize,'direction study')
    export(out,rows,digest)


def export(out,rows,digest):
    results=[]
    probes=[]
    for kind,field,*body in rows:
        if kind=='result':
            op,*values=body
            name='.'+field+'.'+op
            results.append([field,OPERATIONS[int(op)],*values,digest(name),digest(name+'.shadow')])
        else:
            w.require(kind=='probe','unknown output')
            probes.append([field,*body])
    (out/'direction.csv').write_bytes(w.a.encode(HEADER,results))
    (out/'probe.csv').write_bytes(w.a.encode(PROBE,probes))


def check(folder,stage):
    result=table(folder/'direction.csv')
    probe=table(folder/'probe.csv')
    verify(result,probe,stage)
    for op in OPERATIONS:
        members=[r for r in result if r['arm']==op]
        print(op,'surviving fields',sum(int(r['active'])>0 for r in members),
              'final counts',[int(r['active']) for r in members])
    print('Stage 1 challenge endpoints and matched counterfactual checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',choices=['main','alt'])
    p.add_argument('--folder',type=Path,default=HERE/'data')
    p.add_argument('--stage',type=Path,default=HERE/'data')
    a=p.parse_args()
    if a.replay:
        simulate(a.folder,a.replay)
    check(a.folder,a.stage)
