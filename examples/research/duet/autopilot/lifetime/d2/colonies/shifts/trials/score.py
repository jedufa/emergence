"""Run predeclared transfers and check every aggregate against the schedule."""
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
import tempfile
from . import rivals as r, tapes as t
from ..census import check

HERE=Path(__file__).resolve().parent
TREAT=['full','recent','clear','false','sham']
KEYS='survived net alive seen right costs return0 return1 return2 late0 late1 late2 hit0 hit1 hit2 losses'.split()
ADAPT=('update','odd')


def build(folder):
    exe=folder/'assay'
    subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O3',str(HERE/'assay.cpp'),'-o',str(exe)],
                   check=True)
    return exe


def prepare(tapes):
    t.check_tapes(tapes)
    lines=[str(len(tapes))]
    for tape in tapes:
        lines.append(str(len(tape)))
        lines.extend(' '.join(map(str,row)) for row in tape)
    return ('\n'.join(lines)+'\n').encode()


def evaluate(exe,tapes,tables):
    raw=prepare(tapes)
    refs=r.controls()
    lines=[]
    for name,m in [*refs.items(),*tables.items()]:
        check(isinstance(name,str) and not any(ch.isspace() for ch in name),'name')
        trials=1 if name in refs else 5
        bits=[v for row in m for cue in row for v in cue]
        lines.append(' '.join([name,*map(str,[len(m),trials,int(name.startswith('coin')),*bits])]))
    data=subprocess.check_output([exe],input=raw+('\n'.join(lines)+'\n').encode())
    res={}
    for line in data.decode().splitlines():
        name,*values=line.split()
        check(name not in res,'duplicate result')
        arms=TREAT[:1] if name in refs else TREAT
        group=res[name]={}
        n=len(KEYS)
        check(len(values)==n*len(arms),'trial count')
        for i,k in enumerate(arms):
            u=group[k]=dict(zip(KEYS,map(int,values[n*i:n*(i+1)]),strict=True))
            check(0<=u['survived']<=64 and 0<=u['right']<=u['seen']<=u['alive'],'life')
            check(all(0<=u[f'late{p}']<=min(512,u[f'hit{p}']) and
                      u[f'hit{p}']<=u[f'return{p}']<=1024 for p in range(3)),'returns')
            check(u['net']==8*(u['costs']-u['alive']-2*u['losses'])-u['costs'],'energy')
        check(group.get('sham',group['full'])==group['full'],'sham drift')
    baseline={k:res.pop(k)['full'] for k in refs}
    check(set(res)==set(tables),'missing result')
    return res,baseline,hashlib.sha256(raw).hexdigest()


def gates(group,controls):
    full=group['full']
    score={k:v for k,v in controls.items() if not k.startswith(ADAPT)}
    score.update({k:group[k] for k in ('recent','false')})
    margins=[full[f'hit{p}']-max(rival[f'hit{p}'] for rival in score.values()) for p in (1,2)]
    late=min(full['late1'],full['late2'])
    net=full['net']-max(rival['net'] for rival in score.values())
    good=min(margins)*10>=1024 and late>256 and net>0
    return dict(passed=good,margins=margins,late=late,net=net)


def panel(tables,seed=t.TRAIN,condition='change'):
    counts={}
    controls={}
    hashes={}
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp))
        for s in t.SCHEDULES:
            tapes=list(t.generate(s,seed,condition))
            counts[s],controls[s],hashes[s]=evaluate(exe,tapes,tables)
    return counts,controls,hashes


def winners(counts,controls):
    sets=[]
    for name in t.SCHEDULES:
        sets.append({k for k,g in counts[name].items() if gates(g,controls[name])['passed']})
    return sets[0]&sets[1]


def sum_scores(keys,scores):
    sums={arm:Counter() for arm in TREAT}
    for key in keys:
        for arm,c in scores[key].items():
            sums[arm].update(c)
    return sums
