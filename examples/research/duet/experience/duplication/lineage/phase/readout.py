"""Check which matched changes can be read from actual simultaneous hidden values."""
import argparse
from pathlib import Path

if __package__:
    from . import run as phase
else:
    import run as phase
from examples.research.duet.experience.duplication.lineage.function import individual
first, table, require, w = phase.first, phase.table, phase.require, phase.w
FIELDS, PERIODS, DATA = phase.FIELDS, phase.PERIODS, phase.DATA

TABLES=['readout.csv','readers.csv']
ARMS=['history','wide','linear','reverse','single']
GROUPS=['targets','wide','linear','single']
READER=['period','id','width','degree','one','scale','divisor',*['w'+str(k) for k in range(6)]]
HEADER=['period','field','arm',*first.ENDPOINTS,'eligible_changes','changed_signs',
        'changed_scores','exact_checks',*[s+'_'+k for s in ('start','seen','end') for k in GROUPS],
        'sha256']


def customize(cu,level,directory,alternate):
    first.customize(cu,level,directory,alternate)
    path=directory.parent/'duplication/world.cpp'
    old='#include "lineage/function/assay.hpp"'
    text=w.r.opening.replace(path,path.read_text(),old,
         old+'\n#include "lineage/phase/readout.hpp"')
    before='''        const Habitat next(field,interleaved,2,limit,60);
        for (int arm=0;arm<functional::arm_count;++arm)
            functional::challenge(*z,w,next,base,arm);'''
    after='''        for (int period:{2,3,4}) {
            const Habitat next(field,interleaved,period,limit,60);
            for (int op=0;op<readout::operation_count;++op)
                readout::challenge(*z,w,next,base,op);
        }'''
    path.write_text(w.r.opening.replace(path,text,before,after))


def export(out,rows,digest):
    direct=[]
    readers=[]
    for kind,*payload in rows:
        if kind=='reader':
            require(len(payload)==len(READER),'reader width')
            readers.append(payload)
        else:
            require(kind=='result','raw record type')
            p,f,op,*counts=payload
            suffix='.'+p+'.'+f+'.'+op
            direct.append([p,f,ARMS[int(op)],*counts,digest(suffix)])
            require(len(direct[-1])==len(HEADER),'wrong output width')
    (out/'readout.csv').write_bytes(w.a.encode(HEADER,direct))
    (out/'readers.csv').write_bytes(w.a.encode(READER,readers))


def inspect_entry(raw,folder):
    """Independently multiply the integer readers by the original row polynomials."""
    founders,_=individual.fork_rows(raw)
    nets={str(r[0]):r[2] for r in founders if r[4]}
    records=table(folder/'readers.csv')
    require([(int(r['period']),r['id']) for r in records]==
            [(period,uid) for period in PERIODS for uid in nets],'reader identity')
    for r in records:
        net=nets[r['id']]
        poly=[row+[0]*(6-len(net)) for row in individual.fork.coefficients(net)]
        depth=max(i+1 for row in poly for i,x in enumerate(row) if x)
        p=int(r['period'])
        wanted=[int(i==p-1)-int(i==p) for i in range(6)]
        require((len(poly),depth)==(int(r['width']),int(r['degree'])),'network properties')
        one=next(((j,v[p-1]) for j,v in enumerate(poly)
                  if v[p-1] and v==[v[p-1]*x for x in wanted]),(-1,0))
        require(one==(int(r['one']),int(r['scale'])),'one-row reader')
        weights=[int(r['w'+str(i)]) for i in range(6)]
        require(not any(weights[len(net):]),'weights on absent rows')
        observed=[sum(x*y for x,y in zip(column,weights)) for column in zip(*poly)]
        expected=[x*int(r['divisor']) if depth>p else 0 for x in wanted]
        require(observed==expected and int(r['divisor'])>0,'linear identity')


def verify(folder,stage=DATA):
    prior={(r['field'],r['period'],r['arm']):r for r in table(stage/'direction.csv')}
    results=table(folder/'readout.csv')
    readers=table(folder/'readers.csv')
    expected=[(str(f),str(p),arm) for f in FIELDS for p in PERIODS for arm in ARMS]
    require([(r['field'],r['period'],r['arm']) for r in results]==expected,'coverage')
    ids={r['id'] for r in readers}
    require(len(readers)==137*3 and len(ids)==137,'fork coverage')
    starts={}
    for p in PERIODS:
        rows=[r for r in readers if int(r['period'])==p]
        require(len(rows)==137 and {r['id'] for r in rows}==ids,'reader coverage')
        starts[str(p)]=[len(rows),sum(int(r['width'])>p for r in rows),
                        sum(int(r['degree'])>p for r in rows),sum(int(r['one'])>=0 for r in rows)]
    for r in results:
        f,p,arm=r['field'],r['period'],r['arm']
        n,t,d,b,paid,x=map(int,(r[k] for k in first.ENDPOINTS))
        require(0<=n<=512 and 1<=t<=14400 and (not n or t==14400) and
                t<=d<=512*t and 0<=b<=d and 0<=paid<=d and not x,'native counts')
        require(w.a.DIGEST.fullmatch(r['sha256']),'digest')
        require([int(r['start_'+k]) for k in GROUPS]==starts[p],'eligibility drift')
        for s,bound in [('start',137),('seen',d),('end',n)]:
            total,wide,linear,single=[int(r[s+'_'+k]) for k in GROUPS]
            require(0<=single<=linear<=wide<=total<=bound,'nested eligibility')
        selected={'history':'targets','reverse':'linear'}.get(arm,arm)
        eligible=int(r['eligible_changes'])
        require(0<=int(r['changed_scores'])<=int(r['changed_signs'])<=eligible==
                int(r['seen_'+selected]),'substitution count')
        checks=eligible if arm in ('linear','reverse','single') else 0
        require(int(r['exact_checks'])==checks,'missing exact comparison')
        if arm=='history' or (p=='2' and arm in ('wide','linear')):
            ctrl=prior[f,p,'lag'+p]
            require(all(r[k]==ctrl[k] for k in [*first.ENDPOINTS,'sha256','eligible_changes',
                    'changed_signs','changed_scores']) and r['end_targets']==ctrl['final_targets'],
                    'matched history control')
        if not eligible:
            ctrl=prior[f,p,'intact']
            require(all(r[k]==ctrl[k] for k in [*first.ENDPOINTS,'sha256']),'inactive control')
    print('All 75 endpoints, matched controls and exact-check coverage passed.')


def simulate(out,mode,stage=DATA):
    rows,digest=first.execute(out,mode,customize,'hidden readout study')
    export(out,rows,digest)
    inspect_entry(out,out)
    verify(out,stage)


def compare(main,alt):
    return phase.compare(main,alt,tables=TABLES,reexport=export,validate=verify,
                         inspect_entry=inspect_entry)


def check():
    verify(DATA)
    phase.check_receipts('readout_receipts.csv',TABLES)
    outcomes=table(DATA/'readout.csv')
    for p in PERIODS:
        for arm in ARMS:
            rows=[r for r in outcomes if int(r['period'])==p and r['arm']==arm]
            print(p,arm,[int(r['active']) for r in rows])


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
        require(compare(main,alt)==(DATA/'readout_receipts.csv').read_bytes(),'replay drift')
        print('Reproduced both raw manifests and all readout tables.')
