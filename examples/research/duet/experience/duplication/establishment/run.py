"""Paired CPU replay with a short, lower opening balance requirement."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication import run as source
from examples.research.duet.experience.duplication.lineage.run import customize as rename

SEEDS=list(map(int,(HERE.parent/'relative/seeds.txt').read_text().splitlines()))
assert SEEDS==[2936001787+5531*i for i in range(256)]
CHECKS=SEEDS[::16]+[SEEDS[-1]]
METRICS=('ticks decisions births paid growths eligible populated placed inherited lost checks '
         'first_mark first_inherited first_open points all_probes all_changes').split()
EXTRA=('first_birth last_early one two first_both after_founders gather_parents '
       'both_gather both_rest max_generation late_births late_parent first_closed '
       'near_pairs near_ticks first_near below_births first_below '
       'tail_empty tail_one_sex tail_underfunded tail_distant tail_actions tail_selection').split()
COHORT=('n low alone poor_neighbor action_block nonmutual no_child parents '
        'alive energy health age overlap children gathered gained lost_food attempted moved rest_only '
        'low_gathered low_gained low_54 low_rest_only low_attempted low_energy').split()
POP='alive negative rich bred gathered width generation2'.split()
WINDOW='ticks decisions births paid placed deaths'.split()
HASHES={'start':'.start','prefix':'','gate':'.gate','end':'.end'}
ARM=['copy','early54']
COHORTS=['founders','first512','all2400']


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def archived():
    ref={int(r['seed']):r for r in read(HERE.parent/'relative/data/panel.csv') if r['arm']=='copy'}
    assert list(ref)==SEEDS
    return ref


def customize(cu,level,directory,alternate):
    rename(cu,level,directory,alternate)
    path=directory/'world.cpp'
    s=path.read_text()
    for before,after in [
        ('    if (id>256) return;',
         '    establish::death(id,energy,health,age);\n    if (id>256) return;'),
        ('    if (stats.birth) return;',
         '    establish::mating(row,tick,get,choice,minimum);\n    if (stats.birth) return;'),
        ('gate::ready[p]>=60','gate::ready[p]>=establish::threshold'),
    ]:
        s=source.opening.replace(path,s,before,after)
    path.write_text(s)


def simulate(exe,seed,arm,ref):
    row={'seed':str(seed),'arm':ARM[arm]}
    cohorts=[]
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame'
        result=subprocess.run([exe,path],input=f'{seed} {arm}\n',capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(f'{seed} {ARM[arm]} failed. {result.stderr[-1100:]}')
        for rec in csv.reader(result.stdout.splitlines()):
            kind,num,*v=rec
            assert int(num)==arm
            if kind=='cohort':
                ix=int(v.pop(0))
                cohorts.append({'seed':str(seed),'arm':ARM[arm],'cohort':COHORTS[ix],**dict(zip(COHORT,v,strict=True))})
            elif kind in ('population','window'):
                step=v.pop(0)
                data=POP if kind=='population' else WINDOW
                row.update({('at' if k=='alive' else k+'_')+step:x for k,x in zip(data,v,strict=True)})
            else:
                assert kind=='total'
                row.update(dict(zip(METRICS+EXTRA,v,strict=True)))
        for key,suffix in HASHES.items():
            raw=Path(str(path)+suffix).read_bytes()
            assert len(raw)>=265472
            row[key+'_sha256']=sha256(raw).hexdigest()
    assert [r['cohort'] for r in cohorts]==COHORTS
    if not arm and ref is not None:
        check(row,ref)
    return row,cohorts


def check(row,ref):
    early=not int(ref['at4800'])
    keys=['prefix_sha256','at2400','at4800']
    if early:
        keys.extend(METRICS)
        assert row['end_sha256']==ref['entry_sha256'],row['seed']
    for k in keys:
        assert row[k]==ref[k],(row['seed'],k,row[k],ref[k])


def run(folder,mode,reference=None,*,seeds=SEEDS,checks=CHECKS):
    if not __debug__:
        raise RuntimeError('Assertions required')
    refs=archived() if seeds==SEEDS else {}
    folder.mkdir()
    with tempfile.TemporaryDirectory() as root:
        exe=source.opening.build(Path(root),mode,HERE/'early.cpp',customize=customize)
        print('Built',mode,flush=True)
        start=time.monotonic()
        keys=checks if mode=='alt' else seeds
        with (folder/'panel.csv').open('x') as out,(folder/'cohorts.csv').open('x') as life:
            for i,seed in enumerate(keys):
                left=None
                for arm in (0,1):
                    r,cohorts=simulate(exe,seed,arm,refs.get(seed))
                    if not i and not arm:
                        ow=csv.DictWriter(out,fieldnames=r.keys(),lineterminator='\n')
                        lw=csv.DictWriter(life,fieldnames=cohorts[0].keys(),lineterminator='\n')
                        ow.writeheader()
                        lw.writeheader()
                    if not arm:
                        left=r
                    else:
                        assert left['start_sha256']==r['start_sha256']
                    ow.writerow(r)
                    lw.writerows(cohorts)
                    out.flush()
                    life.flush()
                if not i or (i+1)%16==0 or i+1==len(keys):
                    print(f'{i+1}/{len(keys)} pairs elapsed {time.monotonic()-start:.1f} s',flush=True)
    if mode=='alt':
        for name in ('panel.csv','cohorts.csv'):
            expected=[r for r in read(reference/name) if int(r['seed']) in checks]
            assert read(folder/name)==expected
        print(f'All {2*len(checks)} alternate histories identical.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--reference',type=Path,default=HERE/'data')
    a=p.parse_args()
    run(a.out,a.mode,a.reference)
