"""Single fork edit followed by the unchanged frozen challenge."""
import argparse
from pathlib import Path

if __package__:
    from . import run as first
else:
    import run as first
HERE, FIELDS, ENDPOINTS = first.HERE, first.FIELDS, first.ENDPOINTS
table, w = first.table, first.w

OPERATIONS=['intact','clear31','clear22','clear31_22','clear33','clear31_33','clear22_33',
            'clear31_22_33','marked31','target31','target22','target31_22','marked31_target22','sham']
HEADER=['field','arm',*ENDPOINTS,'edited_agents','cleared31','cleared22','cleared33',
        *[f'cost{k}' for k in range(2,7)],
        *[stage+'_'+k for stage in ['start','end'] for k in ['site31','site22','site33','second','earlier']],
        'entry_sha256','sha256']


def customize(cu,level,directory,alternate):
    first.extend(cu,level,directory,alternate,'deletion','operation_count')


def verify(result,stage):
    prior={(r['field'],r['arm']):r for r in table(stage/'results.csv')}
    source=w.reference()[(first.SEED,first.MODE)]
    w.require(len(result)==len(FIELDS)*len(OPERATIONS),'coverage')
    for i,field in enumerate(map(str,FIELDS)):
        for j,op in enumerate(OPERATIONS):
            r=result[i*len(OPERATIONS)+j]
            w.require((r['field'],r['arm'])==(field,op),'case drift')
            a,t,d,b,p,x=map(int,(r[k] for k in ENDPOINTS))
            w.require(0<=a<=512 and 1<=t<=14400 and (not a or t==14400)
                      and t<=d<=512*t and 0<=b<=d and 0<=p<=d and x==0,'native outcome')
            w.require(all(w.a.DIGEST.fullmatch(r[k]) for k in ('entry_sha256','sha256')),'digest')
            w.require(r['entry_sha256']==result[j]['entry_sha256'],'different edited entry')
            if op in ('intact','sham','marked31'):
                key='erase_links' if op=='marked31' else 'intact'
                prev=prior[field,key]
                w.require(all(r[k]==prev[k] for k in [*ENDPOINTS,'sha256']),'Stage 1 control drift')
                if op!='marked31':
                    w.require(r['entry_sha256']==source['entry_sha256'],'intact/sham entry drift')
            if op in ('marked31','marked31_target22'):
                w.require(r['cleared31']=='308','wrong number of marked sites')
            if op in ('target31','target22','target31_22'):
                w.require(r['edited_agents']=='137','incorrect eligible agents')
            w.require([int(r[f'cost{k}']) for k in range(2,7)]==[20,16,59,18,24],'edit distances')
            for k,site in enumerate(('31','22','33')):
                old=int(result[0]['start_site'+site])
                if op!='sham':
                    w.require(int(r['start_site'+site])+int(r['cleared'+site])==old,
                              'site census')
                if j<8 and j&(1<<k):
                    w.require(r['start_site'+site]==r['end_site'+site]=='0','reappearance')
            w.require(int(r['end_second'])+int(r['end_earlier'])<=a,'terminal classification')
            if op in ('clear31_22','target31_22','marked31_target22'):
                w.require(int(r['start_earlier'])>=137,'expected earlier-change calculation')


def simulate(out,mode):
    rows,digest=first.execute(out,mode,customize,'deletion study')
    export(out,rows,digest)


def export(out,rows,digest):
    results=[]
    for kind,field,op,*values in rows:
        w.require(kind=='result','unknown output')
        name='.'+field+'.'+op
        results.append([field,OPERATIONS[int(op)],*values,digest(name+'.entry'),digest(name)])
    (out/'deletion.csv').write_bytes(w.a.encode(HEADER,results))


def check(folder,stage):
    result=table(folder/'deletion.csv')
    verify(result,stage)
    for op in OPERATIONS:
        members=[r for r in result if r['arm']==op]
        print(op,'surviving fields',sum(int(r['active'])>0 for r in members),
              'final counts',[int(r['active']) for r in members])
    print('Exact endpoint, permanent deletion, rescue and sham checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',choices=['main','alt'])
    p.add_argument('--folder',type=Path,default=HERE/'data')
    p.add_argument('--stage',type=Path,default=HERE/'data')
    a=p.parse_args()
    if a.replay:
        simulate(a.folder,a.replay)
    check(a.folder,a.stage)
