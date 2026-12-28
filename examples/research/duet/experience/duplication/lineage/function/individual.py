"""Track the selected original chromosome or one of its three edited variants."""
import argparse
from pathlib import Path

if __package__:
    from . import run as first
else:
    import run as first
from examples.research.duet.experience.duplication.lineage import inspect_fork as fork
HERE, FIELDS, ENDPOINTS = first.HERE, first.FIELDS, first.ENDPOINTS
table, w = first.table, first.w

OPERATIONS=['intact','clear31','clear22','clear31_22']
SHAPES=['second','without31','without22','earlier','other']
HEADER=['field','arm','donor','id','slot','side','age','size','partner','stop','population_at_stop',
        'first_action','lifetime','parent_events','direct_pass','transfers','tagged_births',
        *['born_'+k for k in SHAPES],'lost','peak','copy_ticks','early_copy_ticks',
        *['copies_'+str(k) for k in (64,256,512,1024,4096,14400)],
        *['end_'+k for k in SHAPES],'entry_sha256','stop_sha256']
DONOR_MAP=['donor','id','unordered_pair','strand','expressed_circuit',
           *['parents_'+op for op in OPERATIONS]]
BACKGROUND=['cohort','agents','ordered_pairs','unordered_pairs','expressed_circuits','tagged_strands']


def customize(cu,level,directory,alternate):
    first.customize(cu,level,directory,alternate)
    path=directory.parent/'duplication/world.cpp'
    text=path.read_text()
    include='#include "lineage/function/assay.hpp"'
    text=w.r.opening.replace(path,text,include,include+'\n#include "lineage/function/individual.hpp"')
    before='''        for (int arm=0;arm<functional::arm_count;++arm)
            functional::challenge(*z,w,next,base,arm);'''
    after='''        individual::challenge(*z,w,next,base,0,-1);
        for (int op=1;op<=3;++op) for (int i=0;i<individual::donors;++i)
            individual::challenge(*z,w,next,base,op,i);'''
    path.write_text(w.r.opening.replace(path,text,before,after))


def fork_rows(out):
    agents=sorted(table(HERE.parent/'data/frame.actions.csv'),key=lambda a:int(a['slot']))
    marks=table(HERE.parent/'data/frame.marks.csv')
    marked={(int(m['agent']),int(m['side'])) for m in marks if int(m['site'])==31}
    rows=[]
    for agent,pair,_,_ in fork.parse(out/'frame.entry',agents):
        uid=int(agent['agent'])
        genotype=tuple((n,tuple(values)) for n,values in pair)
        net=fork.express(*pair)
        poly=fork.coefficients(net)[2][:3] if len(net)>=3 else []
        active=[a for a in range(2) if (uid,a) in marked]
        for a in active:
            pair[a][1][31]=0
        target=poly==[-1,2,-1] and fork.coefficients(fork.express(*pair))[2][:3]==[-1,1,-1]
        focal=(target and len(active)==1 and genotype[1-active[0]][0]<3 and
               genotype[active[0]][1][22]==-1 and genotype[active[0]][1][31]==-1)
        rows.append((uid,genotype,net,poly,target,focal,tuple(genotype[a] for a in active)))
    return rows,marked


def background(out):
    rows,_=fork_rows(out)
    cells=[]
    for name,pred in [
        ('fork',lambda r:True),('second',lambda r:r[3]==[-1,2,-1]),
        ('earlier',lambda r:r[3]==[0,1,-1]),('target',lambda r:r[4]),('donors',lambda r:r[5])]:
        group=[r for r in rows if pred(r)]
        cells.append([name,len(group),len({r[1] for r in group}),
                      len({tuple(sorted(r[1])) for r in group}),len({r[2] for r in group}),
                      len({h for r in group for h in r[6]})])
    w.require([r[1] for r in cells]==[512,162,14,137,20],'background census drift')
    pairs,strands,circuits={},{},{}
    labels=[]
    for r in rows:
        if not r[5]: continue
        labels.append([len(labels),str(r[0]),pairs.setdefault(tuple(sorted(r[1])),len(pairs)),
                       strands.setdefault(r[6],len(strands)),circuits.setdefault(r[2],len(circuits))])
    return cells,labels


def verify(result,stage):
    w.require(len(result)==len(FIELDS)*len(OPERATIONS)*20,'coverage')
    prior={(r['field'],r['arm']):r for r in table(stage/'results.csv')}
    source=w.reference()[(first.SEED,first.MODE)]
    unique={}
    donors={}
    for i,field in enumerate(map(str,FIELDS)):
        for j,op in enumerate(OPERATIONS):
            for donor in range(20):
                r=result[(i*4+j)*20+donor]
                w.require((r['field'],r['arm'],r['donor'])==(field,op,str(donor)),'case drift')
                row=tuple(r[k] for k in ('id','slot','side','age','size','partner'))
                w.require(row==donors.setdefault(donor,row),'different starting donor')
                w.require(r['entry_sha256']==unique.setdefault((op,donor),r['entry_sha256']),
                          'fork mutation drift')
                q={k:int(r[k]) for k in HEADER[3:-2]}
                w.require(q['partner']<3<=q['size']<=6 and 0<=q['side']<=1,'donor selection')
                w.require(1<=q['lifetime']<=q['stop']<=14400 and q['lost']<=q['stop']
                          and q['first_action'] in range(7),'timing')
                if op=='intact':
                    ctrl=prior[field,'intact']
                    w.require(q['stop']==14400 and r['stop_sha256']==ctrl['sha256'] and
                              r['entry_sha256']==source['entry_sha256'],'control drift')
                else:
                    w.require(q['stop']==(q['lost'] or 14400),'invalid loss stop')
                w.require(not q['lost'] or q['lost']>=q['lifetime'],'founder beyond tag extinction')
                w.require(0<=q['direct_pass']<=q['parent_events'] and q['direct_pass']<=q['transfers']
                          and q['tagged_births']<=q['transfers']<=2*q['tagged_births'],'transmissions')
                w.require(sum(q['born_'+k] for k in SHAPES)==q['tagged_births'],'birth phenotypes')
                carriers=sum(q['end_'+k] for k in SHAPES)
                w.require(carriers<=q['copies_14400']<=2*carriers and
                          bool(q['copies_14400'])==bool(not q['lost']),'terminal carriers')
                for t in (64,256,512,1024,4096,14400):
                    copies=q['copies_'+str(t)]
                    w.require(0<=copies<=q['peak'] and bool(copies)==(q['lost']==0 or q['lost']>t),
                              'marker loss must be irreversible')
                w.require(0<=q['early_copy_ticks']<=q['copy_ticks']<=q['peak']*q['stop'],'exposure')
                w.require(all(w.a.DIGEST.fullmatch(r[k]) for k in ['entry_sha256','stop_sha256']),
                          'digest format')
    w.require(len(set(unique.values()))==61 and len(set(donors.values()))==20,
              'wrong number of unique entry states')


def simulate(out,mode):
    rows,digest=first.execute(out,mode,customize,'individual study')
    export(out,rows,digest)


def export(out,rows,digest):
    controls=first.historical()
    data=[]
    seen=[]
    backgrounds,labels=background(out)
    for kind,field,*body in rows:
        if kind=='intact':
            w.require([*body,digest('.'+field+'.0.-1')]==controls[int(field),'intact'],
                      'intact metrics drift')
            seen.append(int(field))
        else:
            w.require(kind=='individual','unknown output')
            op,index,*values=body
            w.require(values[0]==labels[int(index)][1],'independent donor census')
            suffix='.'+field+'.'+op+'.'+(index if int(op) else '-1')
            data.append([field,OPERATIONS[int(op)],index,*values,
                         digest(suffix+'.entry'),digest(suffix)])
    w.require(seen==FIELDS,'intact coverage')
    (out/'individual.csv').write_bytes(w.a.encode(HEADER,data))
    (out/'background.csv').write_bytes(w.a.encode(BACKGROUND,backgrounds))
    donors=table(out/'individual.csv')
    for row in labels:
        row.extend(sum(int(r['parent_events']) for r in donors if r['id']==row[1] and r['arm']==op)
                   for op in OPERATIONS)
    (out/'donor_groups.csv').write_bytes(w.a.encode(DONOR_MAP,labels))


def check(folder,stage):
    data=table(folder/'individual.csv')
    verify(data,stage)
    for op in OPERATIONS:
        rows=[r for r in data if r['arm']==op]
        print(op,'parent events',sum(int(r['parent_events']) for r in rows),
              'transmitting donors',sum(int(r['direct_pass'])>0 for r in rows),
              'persisting at 256, 1024, 14400',[
                  sum(int(r['copies_'+str(t)])>0 for r in rows) for t in (256,1024,14400)])
    print('Donor, lifetime, intervention, transmission, loss and terminal checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',choices=['main','alt'])
    p.add_argument('--folder',type=Path,default=HERE/'data')
    p.add_argument('--stage',type=Path,default=HERE/'data')
    a=p.parse_args()
    if a.replay:
        simulate(a.folder,a.replay)
    check(a.folder,a.stage)
