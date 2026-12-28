"""CPU-only phenotypic substitutions at a previously archived Duet fork."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.withdrawal import replay as w

SEED,MODE=w.CASES[0]
FIELDS=[SEED,*w.FIELDS[:4]]
ARMS=['intact','erase_links','erase_target','rescue_target','erase_direct','erase_downstream',
      'formula','silence','positive','negative','reverse_value','previous','current','span',
      'direct_zero','direct_previous','direct_current','direct_reverse','matched_rotate']
ENDPOINTS=['active','ticks','decisions','births','paid','altered']
RESULT=['field','arm',*ENDPOINTS,'carrier_decisions','target_decisions','mature_decisions',
        'changed_scores','target_births','final_targets','clipped','rotated_signs','sha256','shadow_sha256']
AUDIT=['field','arm','sampled_ticks','samples','different','factual_gather','factual_rest','other',
       'wins','losses','credit','regret','good_gather','bad_gather','good_rest','bad_rest']


def customize(cu,level,directory,alternate):
    path=directory.parent/'duplication/world.cpp'
    target="    return std::cout.flush() ? 0 : 1;"
    code="""
    unsigned field;
    while (std::cin>>field) {
        const Habitat next(field,interleaved,2,limit,60);
        for (int arm=0;arm<functional::arm_count;++arm)
            functional::challenge(*z,w,next,base,arm);
    }
"""
    text=w.r.opening.replace(path,path.read_text(),'\n}\n\nint main(',
                             '\n#include "lineage/function/assay.hpp"\n}\n\nint main(')
    path.write_text(w.r.opening.replace(path,text,target,code+target))


def extend(cu,level,directory,alternate,study,count):
    customize(cu,level,directory,alternate)
    path=directory.parent/'duplication/world.cpp'
    text=path.read_text()
    include='#include "lineage/function/assay.hpp"'
    for before,after in [(include,include+f'\n#include "lineage/function/{study}.hpp"'),
                         ('functional::arm_count',f'{study}::{count}'),
                         ('functional::challenge',f'{study}::challenge')]:
        text=w.r.opening.replace(path,text,before,after)
    path.write_text(text)


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def historical():
    source=w.reference()[(SEED,MODE)]
    keys=[*ENDPOINTS,'sha256']
    controls={(SEED,'intact'):[str(source['normal_'+k]) for k in keys]}
    def store(field,arm,r):
        controls[field,arm]=[r[k] for k in keys]
    for r in table(HERE.parents[1]/'withdrawal/data/case0.csv'):
        if r['arm']=='0' and int(r['field']) in FIELDS:
            store(int(r['field']),'intact',r)
    for r in table(HERE.parent/'data/splits.csv'):
        if r['treatment']=='links':
            store(SEED,'erase_links',r)
    for r in table(HERE.parent/'data/fields.csv'):
        if r['treatment']=='links':
            store(int(r['field']),'erase_links',r)
    w.require(len(controls)==len(FIELDS)*2,'missing historical endpoints')
    return controls


def verify_rows(result,audit):
    find={(int(r['field']),r['arm']):r for r in result}
    w.require(len(result)==len(find)==len(FIELDS)*len(ARMS),'incomplete results')
    for key,control in historical().items():
        w.require([find[key][k] for k in [*ENDPOINTS,'sha256']]==control,str(key)+' control drift')
    for field in FIELDS:
        for arm in ARMS:
            r=find[field,arm]
            n,t,d,b,p,x=map(int,(r[k] for k in ENDPOINTS))
            w.require(0<=n<=512 and 1<=t<=14400 and (not n or t==14400) and
                      t<=d<=512*t and 0<=b<=d and 0<=p<=d and x==0,'bad outcome')
            w.require(0<=int(r['mature_decisions'])<=int(r['target_decisions'])
                      <=int(r['carrier_decisions'])<=d,'bad exposure')
            w.require(int(r['changed_scores'])<=int(r['carrier_decisions']) and
                      0<=int(r['final_targets'])<=n and 0<=int(r['target_births'])<=b
                      and int(r['clipped'])<=int(r['mature_decisions']),'bad counts')
            w.require(all(w.a.DIGEST.fullmatch(r[k]) for k in ['sha256','shadow_sha256']),
                      'bad digest')
        for k in RESULT:
            if k not in ('arm','rotated_signs'):
                w.require(find[field,'intact'][k]==find[field,'formula'][k],f'{field} formula {k}')
        w.require(find[field,'formula']['changed_scores']=='0','non-neutral reconstruction')
        subset=[r for r in audit if int(r['field'])==field]
        w.require([r['arm'] for r in subset]==ARMS[-5:],'missing audit arm')
        w.require(len({r['samples'] for r in subset})==1,'unpaired sample counts')
        for r in subset:
            q={k:int(r[k]) for k in AUDIT[2:]}
            w.require(q['sampled_ticks']==(int(find[field,'intact']['ticks'])+18)//19,
                      'wrong sample schedule')
            w.require(q['different']==q['factual_gather']+q['factual_rest']+q['other']
                      and q['wins']+q['losses']<=q['different']<=q['samples']
                      and q['factual_gather']==q['good_gather']+q['bad_gather']
                      and q['factual_rest']==q['good_rest']+q['bad_rest'],'bad action decomposition')
    w.require(len(audit)==5*len(FIELDS),'audit coverage')


def execute(out,mode,adapt,study):
    out.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=adapt)
        print('Built CPU',study,mode,flush=True)
        frame=out/'frame'
        line=' '.join(map(str,[SEED,MODE,*FIELDS]))+'\n'
        with (out/'stdout.txt').open('x') as stdout,(out/'stderr.txt').open('x') as stderr:
            run=subprocess.run([exe,frame],input=line,stdout=stdout,stderr=stderr,text=True)
        w.require(run.returncode==0,(out/'stderr.txt').read_text()[-2000:])
    return collect(out)


def collect(out):
    frame=out/'frame'
    first,*rows=csv.reader((out/'stdout.txt').read_text().splitlines())
    def digest(s):
        return sha256(Path(str(frame)+s).read_bytes()).hexdigest()
    first.extend(map(digest,['','.entry','.0','.1','.2']))
    w.require(first==list(map(str,w.reference()[(SEED,MODE)].values())), 'source drift')
    print('Full historical discovery and five hashes reproduced.',flush=True)
    return rows,digest


def simulate(out,mode):
    rows,digest=execute(out,mode,customize,'function study')
    export(out,rows,digest)


def export(out,rows,digest):
    results=[]
    audits=[]
    for kind,field,arm,*values in rows:
        if kind=='result':
            name='.'+field+'.'+arm
            results.append([field,ARMS[int(arm)],*values,digest(name),digest(name+'.shadow')])
        else:
            w.require(kind=='audit','unknown output')
            audits.append([field,ARMS[int(arm)],*values])
    (out/'results.csv').write_bytes(w.a.encode(RESULT,results))
    (out/'audit.csv').write_bytes(w.a.encode(AUDIT,audits))


def check(folder):
    result=table(folder/'results.csv')
    audit=table(folder/'audit.csv')
    verify_rows(result,audit)
    for arm in ARMS:
        members=[r for r in result if r['arm']==arm]
        print(arm, 'surviving fields',sum(int(r['active'])>0 for r in members),
              'final counts',[int(r['active']) for r in members])
    print('All historical fork, intact, effective clearance, reconstruction and count checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',choices=['main','alt'])
    p.add_argument('--folder',type=Path,default=HERE/'data')
    a=p.parse_args()
    if a.replay:
        simulate(a.folder,a.replay)
    check(a.folder)
