"""CPU challenge of archived controllers across two, three and four hazard phases."""
import argparse
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.lineage.function import (
    run as first, direction, deletion, verify as checks,
)

table, w, require = first.table, first.w, first.w.require
FIELDS=first.FIELDS
DATA=HERE/'data'
PERIODS=[2,3,4]
ARMS=['intact','lag1','lag2','lag3','lag4','lag5','clear31_22']
HARVEST=['gathers','good','bad','earned','lost']
TABLES=['direction.csv','deletion.csv','probe.csv']
HEADER=['build','raw_files','raw_manifest_sha256','table','table_sha256']


def customize(cu,level,directory,alternate):
    first.customize(cu,level,directory,alternate)
    src=directory.parent/'duplication'
    path=src/'world.cpp'
    old='#include "lineage/function/assay.hpp"'
    text=w.r.opening.replace(path,path.read_text(),old,
         old+'\n#include "lineage/function/direction.hpp"\n#include "lineage/function/deletion.hpp"')
    before='''        const Habitat next(field,interleaved,2,limit,60);
        for (int arm=0;arm<functional::arm_count;++arm)
            functional::challenge(*z,w,next,base,arm);'''
    after='''        for (int period:{2,3,4}) {
            const Habitat next(field,interleaved,period,limit,60);
            const auto group=base+"."+std::to_string(period);
            for (int op:{direction::intact,direction::lag1,direction::lag2,
                         direction::lag3,direction::lag4,direction::lag5})
                direction::challenge(*z,w,next,group,op);
            deletion::challenge(*z,w,next,group,3);
        }'''
    path.write_text(w.r.opening.replace(path,text,before,after))
    before='    std::cout<<"result,"<<env.seed'
    after='''    std::cout<<"harvest,"<<env.delay<<','<<env.seed<<','<<op;
    for (long x:{c.gathers,c.good,c.bad,c.earned,c.lost}) std::cout<<','<<x;
    std::cout<<'\\n';
''' + before
    for study in ('direction','deletion'):
        path=src/'lineage/function'/(study+'.hpp')
        path.write_text(w.r.opening.replace(path,path.read_text(),before,after))


def export(out,rows,digest):
    direct=[]
    edits=[]
    probes=[]
    items=iter(rows)
    for field in map(str,FIELDS):
        for period in map(str,PERIODS):
            for arm in ARMS:
                module=deletion if arm=='clear31_22' else direction
                op=str(module.OPERATIONS.index(arm))
                h,*harvest=next(items)
                require(h=='harvest' and harvest[:3]==[period,field,op] and
                        len(harvest)==3+len(HARVEST),'harvest order')
                kind,f,k,*result=next(items)
                require([kind,f,k]==['result',field,op],'result order')
                suffix=f'.{period}.{field}.{op}'
                row=[period,field,arm,*result]
                if module is deletion:
                    edits.append([*row,digest(suffix+'.entry'),digest(suffix),*harvest[3:]])
                else:
                    direct.append([*row,digest(suffix),digest(suffix+'.shadow'),*harvest[3:]])
                if arm=='intact':
                    tag,f,*values=next(items)
                    require([tag,f]==['probe',field],'probe order')
                    probes.append([period,field,*values])
    require(not list(items),'unexpected raw record')
    for name,head,data in zip(TABLES,([*direction.HEADER,*HARVEST],
                                       [*deletion.HEADER,*HARVEST],direction.PROBE),
                              (direct,edits,probes)):
        require(all(len(row)==len(head)+1 for row in data),'column drift')
        (out/name).write_bytes(w.a.encode(['period',*head],data))


def verify(folder):
    for name,header in zip(TABLES,(direction.HEADER,deletion.HEADER,direction.PROBE)):
        data=table(folder/name)
        old=[r for r in table(first.HERE/'data'/name) if r.get('arm','intact') in ARMS and
             (name!='deletion.csv' or r['arm']=='clear31_22')]
        keys=[(r['field'],r.get('arm')) for r in old]
        require(len(keys)==(30 if name=='direction.csv' else 5),'reference coverage')
        reference=dict(zip(keys,old))
        order=[(f,str(p),op) for f in map(str,FIELDS) for p in PERIODS
               for fld,op in keys if fld==f]
        require([(r['field'],r['period'],r.get('arm')) for r in data]==order,'phase coverage')
        for r in data:
            ctrl=reference[r['field'],r.get('arm')]
            if r['period']=='2':
                require([r[k] for k in header]==[ctrl[k] for k in header],'two-phase drift')
            if name=='probe.csv':
                require(0<=int(r['simple'])<=int(r['same_site'])<=int(r['samples']),'probe count')
                require(sum(int(r[k]) for k in ('positive_alone','negative_alone','both','neither'))
                        ==int(r['simple']),'probe partition')
                continue
            n,t,d,b,p,x=map(int,(r[k] for k in first.ENDPOINTS))
            require(0<=n<=512 and 1<=t<=14400 and (not n or t==14400)
                    and t<=d<=512*t and 0<=b<=d and 0<=p<=d and x==0,'native outcome')
            gathered,good,bad,earned,lost=map(int,(r[k] for k in HARVEST))
            require(0<=good+bad<=gathered<=d and 0<=good<=earned<=7*good and
                    0<=bad<=lost<=7*bad,'signed harvest accounting')
            require(all(w.a.DIGEST.fullmatch(r[k]) for k in header if k.endswith('sha256')),
                    'state digest')
            if name=='deletion.csv':
                require(r['entry_sha256']==ctrl['entry_sha256'] and
                        r['end_site31']==r['end_site22']==r['end_second']=='0','edit drift')
            else:
                require(0<=int(r['changed_scores'])<=int(r['eligible_changes'])
                        <=int(r['mature_decisions'])<=int(r['target_decisions'])<=d,'eligibility')
                require(0<=int(r['final_targets'])<=n,'terminal counts')
    print('All 105 endpoints, 35 historical matches and five prior probe controls passed.')


def simulate(out,mode):
    rows,digest=first.execute(out,mode,customize,'phase study')
    export(out,rows,digest)
    verify(out)


def compare(main,alt,*,tables=TABLES,reexport=export,validate=verify,inspect_entry=None):
    receipts=[]
    for mode,path in [('main',main),('alt',alt)]:
        count,digest=checks.raw(path)
        with tempfile.TemporaryDirectory() as work:
            scratch=Path(work)
            reexport(scratch,*first.collect(path))
            validate(scratch)
            if inspect_entry:
                inspect_entry(path,scratch)
            for name in tables:
                require((path/name).read_bytes()==(scratch/name).read_bytes(),'raw export mismatch')
                receipts.append([mode,count,digest,name,checks.digest(path/name)])
    half=len(tables)
    require([r[1:] for r in receipts[:half]]==[r[1:] for r in receipts[half:]],'CPU builds disagree')
    return w.a.encode(HEADER,receipts)


def check_receipts(name,tables):
    receipts=table(DATA/name)
    require([(r['build'],r['table']) for r in receipts]==
            [(mode,name) for mode in ('main','alt') for name in tables],'receipt coverage')
    require(len({(r['raw_files'],r['raw_manifest_sha256']) for r in receipts})==1,'different builds')
    # Seven native controls/log files per study, plus the endpoint,
    # shadow and/or edited entry files expected from that experiment.
    count={'receipts.csv':217,'readout_receipts.csv':82,'sign_receipts.csv':37}
    require(int(receipts[0]['raw_files'])==count[name] and
            w.a.DIGEST.fullmatch(receipts[0]['raw_manifest_sha256']),'raw manifest coverage')
    for r in receipts:
        require(checks.digest(DATA/r['table'])==r['table_sha256'],'table digest')


def check():
    verify(DATA)
    check_receipts('receipts.csv',TABLES)
    for period in PERIODS:
        for arm in ARMS:
            records=table(DATA/('deletion.csv' if arm=='clear31_22' else 'direction.csv'))
            group=[r for r in records if int(r['period'])==period and r['arm']==arm]
            print(period,arm,[int(r['active']) for r in group])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',type=Path,help='new output directory for two CPU builds')
    a=p.parse_args()
    check()
    if a.replay:
        a.replay.mkdir()
        main,alt=a.replay/'main',a.replay/'alt'
        simulate(main,'main')
        simulate(alt,'alt')
        require(compare(main,alt)==(DATA/'receipts.csv').read_bytes(),'replay drift')
        print('Reproduced both raw manifests and all numerical tables.')
