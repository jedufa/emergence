"""Cross food persistence with gap parity in the same randomly founded digital ecology."""
from argparse import ArgumentParser
import csv
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile
from .. import lineage as l, experiment as x
from ..replication.generate import change, PARENT

HERE=Path(__file__).resolve().parent
SEEDS=range(2000000,2000512)


def generate(alt=False):
    src=(HERE.parent/'evolve.cpp').read_text()
    x.check(sha256(src.encode()).hexdigest()==PARENT,'original driver mismatch')
    main=src.split('    for (int id=0;id<128;')[0]
    # g=0,1,2,3 for stable/odd, reversed/odd, stable/even, reversed/even.
    main=change(main,'if (gap && pick(food,6)==0) x.gap=2+pick(food,4);','''if (pick(food,6)==0) {
                    const int long_gap=pick(food,2);
                    x.gap=gap<2 ? 3 : 2+2*long_gap;
                }''')
    if alt:
        # Apply the unobservable change immediately after the final signed reward.
        main=change(main,'x.energy+=balance;', '''x.energy+=balance;
            if (cue && x.gap && (gap==1 || gap==3)) x.sign=-x.sign;''')
    else:
        main=change(main,'--x.gap; ++blanks;', '''--x.gap; ++blanks;
                if (!x.gap && (gap&1)) x.sign=-x.sign;''')
    main+="""
    for (int i=2000000;i<2000512;++i)
        for (int k=0;k<4;++k) for (int m=0;m<2;++m) run(i,k,m);
    return std::cout.flush() ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'run.cpp'
        source.write_text(main)
        exe=source.with_suffix('')
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O2' if alt else '-O3',
                        str(source),'-o',str(exe)],check=True)
        return subprocess.check_output([exe])


def classify(g):
    if g==-1:
        return 'absent'
    if l.preference(g):
        return 'retain'
    def toggle(target,cue,good):
        if not cue:
            return False,-target
        return l.persistent(target,cue,good)
    if any(l._agree(g,t,toggle) for t in x.SIGNS):
        return 'toggle'
    return 'other'


def decode(path):
    with path.open() as stream:
        rows={}
        for d in csv.DictReader(stream):
            r={k:int(v) for k,v in d.items()}
            key=r['id'],r['gap'],r['mutate']
            x.check(key not in rows and r['live']==256+r['births']-r['deaths']-r['displaced'],
                    'accounting')
            x.check((r['draw']==-1)==(r['live']==0),'missing draw')
            rows[key]=r
    x.check(set(rows)==set(product(SEEDS,range(4),range(2))),'assignments')
    return rows


def report(path):
    rows=decode(path)
    original={i:l.founders(i) for i in SEEDS}
    prior={i:set(map(classify,gs)) for i,gs in original.items()}
    result={'arms':{},'total_decisions':sum(r['offers']+r['blanks'] for r in rows.values())}
    groups={}
    for gap,m in product(range(4),range(2)):
        name=f'{gap}{m}'
        counted=Counter()
        for i in SEEDS:
            r=rows[i,gap,m]
            label=classify(r['draw'])
            counted[label]+=1
            if label!='absent':
                x.check(r['founder'] in original[i],'wrong pool')
                x.check(m or r['founder']==r['draw'],'mutation in copy control')
                if label not in prior[i]:
                    counted['new_'+label]+=1
            groups.setdefault((name,label),set()).add(i)
        result['arms'][name]=dict(counted)
    for label,a,b in [('toggle','11','01'),('retain','01','11'),('toggle','11','31')]:
        u,v=(groups.get((k,label),set()) for k in (a,b))
        r=x.compare(u,v)
        r.update(ties=len(SEEDS)-len(u^v),adjusted_p=min(1.,3*r['paired_p']))
        result[label+'_'+a+'_'+b]=r
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--generate',type=Path,help='write new verified CSV instead of reading archive')
    args=cli.parse_args()
    path=args.generate or HERE/'pools.csv'
    if args.generate:
        primary=generate()
        x.check(primary==generate(True),'hidden flip implementation disagreement')
        with path.open('xb') as f:
            f.write(primary)
    print(json.dumps(report(path),sort_keys=True,indent=2))
