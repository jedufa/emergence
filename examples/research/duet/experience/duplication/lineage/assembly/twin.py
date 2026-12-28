"""Track the later copied row and remove only its unchanged physical descendants."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.lineage.assembly import run as source
from examples.research.duet.experience.duplication.lineage.assembly import analyze as a
from examples.research.duet.experience.duplication.lineage import fields
w=source.w
ORDER=[source.SEED,*fields.FIELDS]
MASKS=[0,1,2,4,8,14,15]
SITES=(31,36,45,47)
METRICS=(*w.r.MEASURES,'sha256')


def customize(cu,level,directory,alternate):
    path=directory.parent/'duplication/world.cpp'
    s=path.read_text()
    for before,after in [
        ('}\n\nint main(int argc,char** argv) {',
         '#include "lineage/assembly/twin.hpp"\n}\n\nint main(int argc,char** argv) {'),
        ('    Spare w(argv[1]);','    Twin w(argv[1]);'),
        ('    return std::cout.flush() ? 0 : 1;',
         '    twin_trials(*z,w,base);\n    return std::cout.flush() ? 0 : 1;'),
    ]:
        s=w.r.opening.replace(path,s,before,after)
    path.write_text(s)


def controls(rows):
    field_links=a.read(HERE.parent/'data/fields.csv')
    single=next(r for r in a.read(HERE.parent/'data/splits.csv') if r['treatment']=='links')
    original=next(r for r in a.read(HERE.parent/'data/prevention.csv') if r['arm']=='factual')
    expected={(source.SEED,0):[original['normal_'+k] for k in METRICS]}
    expected.update({(int(r['field']),0):[r[k] for k in METRICS]
                     for r in a.read(HERE.parents[1]/'withdrawal/follow.csv') if r['arm']=='0'})
    expected[source.SEED,1]=[single[k] for k in METRICS]
    expected.update({(int(r['field']),1):[r[k] for k in METRICS]
                     for r in field_links if r['treatment']=='links'})
    assert [(int(r['field']),int(r['mask'])) for r in rows]==[(f,m) for f in ORDER for m in MASKS]
    for r in rows:
        mask=int(r['mask'])
        if mask in (0,1):
            assert [r[k] for k in METRICS]==expected[int(r['field']),mask]
            assert int(r['entries'])==308*mask and int(r['agents'])==207*mask


def descent(folder):
    carried={}
    for r in birth_records(folder):
        flags=[]
        for side in range(2):
            prior=carried.get(a.parent(r,side),0)
            mask=sum(1<<i for i,k in enumerate(SITES)
                     if prior & (1<<i) and a.site(a.actual(r,side),k)==-1)
            if r.agent==114612 and side==1:
                assert not mask and r.tick==39025 and a.site(r.final1,31)==-1
                mask=1
            assert bool(mask&1)==bool(r.marked & (1<<side))
            if r.agent==139957 and side==0:
                assert mask==1 and r.tick==47545
                assert len(r.pre0)==36 and len(r.final0)==52
                assert [a.site(r.final0,k) for k in SITES]==[-1]*4
                mask=15
            if mask:
                carried[r.agent,side]=mask
            flags.append(mask)
        yield r,flags


def genealogy(folder,out):
    """Independently recover changed genotypes and fork masks from Stage A."""
    for r in a.read(HERE/'data/receipt.csv'):
        if r['file'] in ('frame.births.csv','frame.alive.csv'):
            assert sha256((folder/r['file']).read_bytes()).hexdigest()==r['sha256']
    alive={int(r['agent']) for r in a.read(folder/'frame.alive.csv')}
    events=a.read(out/'twin_first.csv')
    witnesses={int(r['agent']) for r in events}
    totals=Counter()
    first={}
    counts=Counter()
    examples=[]
    for r,flags in descent(folder):
        if r.agent in alive:
            for arm in MASKS:
                counts[arm,'agents']+=bool((flags[0]|flags[1])&arm)
                counts[arm,'entries']+=sum((mask&arm).bit_count() for mask in flags)
        if not (flags[0]|flags[1])&14:
            continue
        net=a.decoder.express(a.decode(r.final0),a.decode(r.final1))
        p=a.decoder.coefficients(net)
        dd=p[3][:4]==[-1,2,-1,0]
        direct=len(set(net[3][2]))>1
        kinds={'any':True,'all_three_on_one_strand':any((v&14)==14 for v in flags),
               'also_old':bool(r.marked),'direct':direct,'fourth_DD':dd,
               'both_DD':dd and p[2]==p[3],'same_formula':p[2]==p[3],
               'fourth_DD_direct':dd and direct,'outgoing':any(n[1][3] for n in net[4:])}
        select=r.agent in witnesses or r.agent==144429
        for reason,present in kinds.items():
            if not present:
                continue
            if reason not in first:
                select=True
                first[reason]=(r.agent,r.tick)
            totals[reason,'births']+=1
            totals[reason,'fork']+=int(r.agent in alive)
        if select:
            examples.append([r.agent,r.tick,*flags,r.pre0,r.point0,r.width0,r.final0,
                             r.pre1,r.point1,r.width1,r.final1,a.nums(p[2]),a.nums(p[3]),a.nums(net[3][2])])
            for e in events:
                if int(e['agent'])!=r.agent:
                    continue
                assert flags==[int(e['marks0']),int(e['marks1'])]
                history=list(map(int,e['history'].split()))
                assert int(e['decision'])==r.tick+int(e['age'])+1
                assert a.nums(a.decoder.evaluate(net,history)[0])==e['live_h']
                alt=[a.decode(s) for s in (r.final0,r.final1)]
                for mask,(_,v) in zip(flags,alt):
                    for i,k in enumerate(SITES):
                        if (mask&14)&(1<<i):
                            v[k]=0
                edited=a.decoder.express(*alt)
                assert a.nums(a.decoder.evaluate(edited,history)[0])==e['removed_h']
                witnesses.discard(r.agent)
    assert not witnesses
    for row in a.read(out/'twin_fields.csv'):
        for k in ('agents','entries'):
            assert int(row[k])==counts[int(row['mask']),k]
    a.write(out,'twin_origins.csv',['cohort','first_agent','birth','births','at_fork'],
            [[k,*v,totals[k,'births'],totals[k,'fork']] for k,v in first.items()])
    a.write(out,'twin_genomes.csv',['agent','birth','marks0','marks1','pre0','point0','width0','final0',
                                  'pre1','point1','width1','final1','third','fourth','motor4'],examples)


def birth_records(folder):
    with (folder/'frame.births.csv').open() as f:
        rows=csv.reader(f)
        assert tuple(next(rows))==a.Birth._fields
        for row in rows:
            if int(row[0])>=114612:
                yield a.Birth(*map(int,row[:7]),*row[7:])


def simulate(root, mode, trace):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Built later-copy observer',mode,flush=True)
        frame=root/'frame'
        with (root/'stdout.txt').open('x') as out,(root/'stderr.txt').open('x') as err:
            result=subprocess.run([exe,frame],input=' '.join(map(str,[source.SEED,source.MODE,*ORDER]))+'\n',
                                  stdout=out,stderr=err,text=True)
        w.require(result.returncode==0,(root/'stderr.txt').read_text()[-2000:])
    def digest(s):
        return sha256(Path(str(frame)+s).read_bytes()).hexdigest()
    with (root/'stdout.txt').open() as f:
        row,*treatments=csv.reader(f)
    row.extend(map(digest,source.SUFFIXES))
    ref=w.reference()[(source.SEED,source.MODE)]
    w.require(row==list(map(str,ref.values())), 'historical source drift')
    for r in treatments:
        r.append(digest('.'+r[0]+'.'+r[1]+'.2'))
    for t in ('counts','first','patterns'):
        (root/f'twin_{t}.csv').write_bytes((root/f'frame.twin_{t}.csv').read_bytes())
    a.write(root,'twin_fields.csv',['field','mask','entries','agents',*METRICS],treatments)
    controls(a.read(root/'twin_fields.csv'))
    genealogy(trace,root)
    print('All historical controls and independently reconstructed counts matched',mode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    p.add_argument('--trace',type=Path,required=True)
    opt=p.parse_args()
    simulate(opt.out,opt.mode,opt.trace)
