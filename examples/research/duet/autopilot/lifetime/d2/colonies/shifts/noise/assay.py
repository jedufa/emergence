"""Fresh lives with matched world changes independent of interruptions."""
from argparse import ArgumentParser
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from random import Random
import tempfile
from . import read as d
from ..archive import extensions
from ..trials import score as s
from ..trials.run import encode

SEED=90612911
KEYS=('correct','energy','survival','returns','whole_correct','whole_seen')


def generate(noise,seed=SEED):
    cue,changes,shocks,false,coins=(Random(seed+i) for i in range(5))
    for rep in range(16):
        # Exogenous events are shared. Do not condition schedule on what was eaten.
        blocks=[]
        for j in range(49):
            n=6
            if j:
                n=1
                while cue.randrange(5):
                    n+=1
            q=[(cue.choice((-1,1)),shocks.randrange(32),false.randrange(32)) for _ in range(n)]
            blocks.append((q,changes.randrange(16),false.randrange(16),coins.randrange(2)))
        decoy=false.choice((-1,1)),false.randrange(2)
        for sign,m in s.t.POLARITIES:
            fake,y=decoy
            tape=[]
            for j,(q,f,g,toss) in enumerate(blocks):
                if j:
                    m^=(f==0)
                    y^=(g==0)
                    if m:
                        sign=-sign
                    if y:
                        fake=-fake
                    tape.append((0,0,0,toss,-1))
                for i,(c,x,z) in enumerate(q):
                    if x<noise:
                        sign=-sign
                    if z<noise:
                        fake=-fake
                    tape.append((c,int(c==sign),int(c==fake),0,j-1 if i==0 else -1))
            yield tuple(tape)


def compare(values):
    out=d.c.paired(sum(x>0 for x in values),sum(x<0 for x in values),len(values))
    out['net']=sum(values)
    return out


def brief(score):
    return [sum(score['hit'+str(i)] for i in range(3)),score['net'],score['survived'],
            sum(score['return'+str(i)] for i in range(3)),score['right'],score['seen']]


def compare_sets(a,b):
    common=sorted(set(a)&set(b))
    left=set(a)-set(b)
    right=set(b)-set(a)
    out={}
    for j,key in enumerate(KEYS):
        out[key]=compare([a[i][j]-b[i][j] for i in common])
    return dict(paired=len(common),active_only=len(left),masked_only=len(right),pairs=out)


def screening(m):
    return tuple(int(extensions.challenge(None,machine=m,mode=which)['passes'])
                 for which in extensions.MODES)


def probes(tables,groups):
    tests={n:screening(m) for n,m in tables.items()}
    out={}
    for label,group in groups.items():
        combinations=Counter(''.join(map(str,tests[x])) for x in group.values())
        out[label]=dict(drawn=len(group),counts=dict(combinations))
    return out


def tables_for(warm,rows,ids=d.IDS):
    groups={'warm':{}}
    tables={}
    for i in ids:
        v=warm[i,d.c.CUTS[-1]]['draw']
        if v is not None:
            code='w'+format(v,'x')
            groups['warm'][i]=code
            tables[code]=s.r.evolved(v)
        for noise,enabled in d.CASES:
            group=groups.setdefault(str(noise)+str(enabled),{})
            r=rows[i,noise,enabled,d.CUTS[-1]]
            if r['live']:
                code=str(enabled)+'-'+r['draw']
                tables[code]=d.machine(r['draw'],enabled)
                group[i]=code
    return tables,groups


def rollup(values,controls,groups,ids):
    results={}
    outcomes={}
    for name,y in groups.items():
        arm={}
        for treatment in s.TREAT:
            people={i:brief(values[code][treatment]) for i,code in y.items()}
            if treatment=='full':
                outcomes[name]=people
            arm[treatment]=dict(zip(KEYS,map(sum,zip(*people.values(),strict=True))))
        results[name]=dict(observed=len(y),scores=arm)
    pairs={}
    for noise in (0,1):
        a,b=[outcomes[f'{noise}{enabled}'] for enabled in (1,0)]
        out=compare_sets(a,b)
        out['assigned_correct']=compare([a.get(i,[0])[0]-b.get(i,[0])[0] for i in ids])
        pairs[noise]=out
    return dict(groups=results,control={k:dict(zip(KEYS,brief(v),strict=True))
                                         for k,v in controls.items()},contrasts=pairs)


def audit(warm,rows,digest,ids=d.IDS,save=None):
    tables,groups=tables_for(warm,rows,ids)
    out=dict(ledger=digest,keys=list(extensions.MODES),probes=probes(tables,groups))
    with tempfile.TemporaryDirectory() as work:
        exe=s.build(Path(work))
        for noise in (0,1):
            tapes=list(generate(noise))
            values,controls,h=s.evaluate(exe,tapes,tables)
            data=encode(values)
            if save:
                with (save/f'scores{noise}.json').open('xb') as f:
                    f.write(data)
            out['noise'+str(noise)]=dict(rollup(values,controls,groups,ids),tape=h,
                                         scores_sha256=sha256(data).hexdigest(),
                                         signed_per_orientation=sum(x[0]!=0 for tape in tapes[::4] for x in tape))
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',nargs='?',type=Path,default=d.g.HERE/'ledger')
    cli.add_argument('--save',type=Path)
    a=cli.parse_args()
    print(json.dumps(audit(*d.read(a.folder),save=a.save),sort_keys=True,indent=2))
