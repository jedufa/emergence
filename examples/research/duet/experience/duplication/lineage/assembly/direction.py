"""Check the first directional response and all subsets of eight circuit sites."""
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
from examples.research.duet.experience.duplication.lineage.assembly import run as source
from examples.research.duet.experience.duplication.lineage.assembly import analyze as a
w=source.w
SITES=(*a.SITE,24,29)


def customize(cu,level,directory,alternate):
    source.customize(cu,level,directory,alternate)
    # Copy the native selector in the private tree and expose the seven
    # final scores. The original controller always selects real actions.
    text=cu.read_text()
    i=text.index('__device__ int controller_action(')
    j=text.index('__device__ __forceinline__ std::uint16_t movement_target(',i)
    clone=text[i:j]
    for before,after in [
        ('controller_action(', 'assembly_native_scores('),
        ('const int gather_offset = 0','const int gather_offset'),
        ('const int* action_adjustments = nullptr','const int* action_adjustments, int* all_scores'),
        ('        if (score > selected_score)', '        all_scores[action]=score;\n        if (score > selected_score)'),
    ]:
        clone=w.r.opening.replace(cu,clone,before,after)
    cu.write_text(text[:j]+clone+text[j:])
    path=directory.parent/'duplication/lineage/assembly/observer.hpp'
    text=path.read_text()
    for before,after in [
        ('    explicit Assembly(', '    #include "direction.hpp"\n    explicit Assembly('),
        ('        births<<"agent', '''        prefix_path=path;
        contexts.open(path+".contexts.csv");
        contexts<<"decision,good_prior,bad_prior,factual,strand0,strand1,history,base_scores\\n";
        births<<"agent'''),
        ('            bool now[]={hidden', '''            orientation(z,j,key,sites,good,bad,live_g,live_b,edit_g,edit_b,real,before);
            bool now[]={hidden'''),
        ('            births.flush();', '            write_orientation();\n            births.flush();'),
    ]:
        text=w.r.opening.replace(path,text,before,after)
    path.write_text(text)


def recompute(folder):
    contexts=a.read(folder/'contexts.csv')
    masks=a.read(folder/'masks.csv')
    directions=a.read(folder/'directions.csv')
    assert sum(int(x['eligible']) for x in directions)==292139
    assert len(masks)==256 and contexts
    responses={}
    for m,t in enumerate(masks):
        responses[m]={}
        assert int(t['mask'])==m
        count=[0,0,0,0]
        for ctx in contexts:
            sides=[a.decode(ctx['strand'+str(b)]) for b in (0,1)]
            for i,k in enumerate(SITES):
                if not (m & (1<<i)):
                    for _,s in sides:
                        if k<len(s):
                            s[k]=0
            net=a.decoder.express(*sides)
            base=list(map(int,ctx['base_scores'].split()))
            def choose(prior):
                history=list(map(int,ctx['history'].split()))
                history[2]=int(prior)
                _,v=a.decoder.evaluate(net,history)
                values=[b+96*p for p,b in zip(v,base)]
                return values.index(max(values))
            plus=choose(ctx['good_prior'])
            minus=choose(ctx['bad_prior'])
            responses[m][int(ctx['decision'])]=(plus,minus)
            if m==255:
                assert choose(ctx['history'].split()[2])==int(ctx['factual'])
            if ctx['decision']=='49083':
                assert (plus,minus)==(int(t['at_49083_good']),int(t['at_49083_bad']))
            count[0 if plus==minus else 1 if plus==5 else 2 if minus==5 else 3]+=1
        assert int(t['eligible'])==len(contexts)
        assert count==[int(t[k]) for k in ('same','gather_good_only','gather_bad_only','other_split')]
    print(f'Independent recomputation matched {len(contexts)*256*2} paired-context action evaluations.')
    return responses


def simulate(root, mode):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Built directional observer',mode,flush=True)
        frame=root/'frame'
        with (root/'stdout.txt').open('x') as out,(root/'stderr.txt').open('x') as err:
            result=subprocess.run([exe,frame],input=f'{source.SEED} {source.MODE}\n',stdout=out,stderr=err,text=True)
        w.require(result.returncode==0,(root/'stderr.txt').read_text()[-2000:])
    row=next(csv.reader((root/'stdout.txt').read_text().splitlines()))
    row.extend(sha256(Path(str(frame)+s).read_bytes()).hexdigest() for s in source.SUFFIXES)
    ref=w.reference()[(source.SEED,source.MODE)]
    w.require(row==list(map(str,ref.values())), 'historical source drift')
    for r in a.read(HERE/'data/receipt.csv'):
        p=root/r['file']
        w.require(sha256(p.read_bytes()).hexdigest()==r['sha256'], 'prior observation drift')
    for table in ('contexts.csv','masks.csv','directions.csv'):
        (root/table).write_bytes((root/('frame.'+table)).read_bytes())
    recompute(root)
    print('All historical state, measurement and earlier trace digests matched',mode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    p.add_argument('--check',action='store_true')
    a1=p.parse_args()
    if a1.check:
        recompute(a1.out)
    else:
        simulate(a1.out,a1.mode)
