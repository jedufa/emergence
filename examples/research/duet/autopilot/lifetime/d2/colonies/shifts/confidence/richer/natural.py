"""Nonintervening population replay and next-offer counterfactuals for one sampled table."""
from argparse import ArgumentParser
import json
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import tempfile
from . import generate as g, intervene as v, benefit
from .. import assay as a, report as r

FIELDS = ('life birth slot tick before gap cue underlying paid took net state destination').split()


def instrument(code):
    warm,body = g.driver().split('void branch(')
    edit = g.g.old.source.n.g.edit
    body = edit(body, '    int start=live;', '''
    struct Watch { int life=0, birth=0; };
    Watch w[N];
    int serial=0;
    const std::string target="TARGET";
    int start=live;'''.replace('TARGET',code))
    body = edit(body,'    auto initial=stored(pop);','''
    for(int j=0;j<N;++j) if(noise && pop[j].energy>0) assert(pop[j].g.text()!=target);
    auto initial=stored(pop);''')
    body = edit(body,'int cue=0, paid=x.sign;', 'int gap=x.gap; int cue=0, paid=x.sign;')
    body = edit(body,'                a.takes+=grab;', '''
                if(w[j].life)
                    std::cerr<<w[j].life<<' '<<w[j].birth<<' '<<j<<' '<<tick+1<<' '
                             <<x.energy<<' '<<gap<<' '<<cue<<' '<<x.sign<<' '<<paid<<' '
                             <<grab<<' '<<net<<' '<<u<<' '<<dst<<'\\n';
                a.takes+=grab;''')
    body = edit(body,'                pop[slot]=child;', '''
                if(w[slot].life && pop[slot].energy>0)
                    std::cerr<<"out "<<w[slot].life<<' '<<tick+1<<'\\n';
                ++serial;
                w[slot]={noise && child.g.text()==target?serial:0,tick+1};
                if(w[slot].life) std::cerr<<"born "<<serial<<' '<<tick+1<<'\\n';
                pop[slot]=child;''')
    body = edit(body,'    }\n}\nint main(','''    }
    for(int j=0;j<N;++j) if(w[j].life && pop[j].energy>0)
        std::cerr<<"live "<<w[j].life<<' '<<tick<<'\\n';
}
int main(''')
    return warm+'void branch('+body


def replay(pool,code):
    original = g.HERE/'ledger'/f'{pool-pool%32}.txt'
    pair=(f'{pool} '.encode(),f'b {pool} '.encode())
    data=b''.join(line for line in original.read_bytes().splitlines(True) if line.startswith(pair))
    a.check(len(data.splitlines())==9,'snapshot count')
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'observe.cpp'
        source.write_text(instrument(code))
        exe=g.g.old.BASE.build(Path(work),False,source)
        proc=subprocess.run([exe,str(pool),str(pool+1)],check=True,capture_output=True)
    a.check(proc.stdout==data,'population changed')
    return proc.stderr.decode().splitlines(),sha256(data).hexdigest()


def read(lines,code):
    t = a.archive.machine(code, True)
    lives = {}
    for line in lines:
        label,*rest=line.split()
        if label in ('born','out','live'):
            i,tick=map(int,rest)
            if label=='born':
                a.check(i not in lives,'duplicate birth')
                lives[i]=dict(birth=tick,rows=[])
            else:
                rec=lives[i]
                a.check('end' not in rec and tick==rec['birth']+len(rec['rows']),'life boundary')
                rec.update(end=label,at=tick)
            continue
        row=dict(zip(FIELDS,map(int,line.split()),strict=True))
        rec=lives[row['life']]
        rows=rec['rows']
        a.check('end' not in rec and row['birth']==rec['birth']==row['tick']-len(rows)-1,'age')
        prior=rows[-1] if rows else None
        e=prior['before']+prior['net'] if prior else 64
        a.check(row['before']==(e-64 if e>=128 else e) and
                row['state']==(prior['destination'] if prior else 0),'continuity')
        if prior:
            a.check(row['slot']==prior['slot'] and
                    (not prior['gap'] or row['gap']==prior['gap']-1),'slot or gap')
        k=row['cue']+1
        take,lo,hi=t[row['state']][k]
        x=9 if row['paid']==row['cue'] else -10
        a.check(bool(row['gap'])==(k==1) and row['took']==take and
                row['net']==(x if take else -1) and
                row['destination']==(hi if take and x>0 else lo),'choice')
        rows.append(row)
        if row['before']+row['net']<=0:
            rec.update(end='death',at=row['tick'])
    a.check(all('end' in rec for rec in lives.values()),'unterminated')
    return lives


def run(write=False):
    data=json.loads((g.HERE/'opportunities.json').read_text())
    first,example=next((int(i),x['example']) for i,x in data['by_pool'].items() if x['example'])
    cases=[(v.POOL,v.selected(),None),
           (first,benefit.targets()[first][example['one']['table']-1][1],example)]
    summary={}
    for pool,code,witness in cases:
        log,sha=replay(pool,code)
        a.check(sha==data['by_pool'][str(pool)]['ledger_sha256'],'ledger')
        lives=read(log,code)
        i=witness['one']['life'] if witness else next(iter(lives))
        if not witness:
            a.check(len(lives)==1,'selected genotype copies')
        full=lives[i]
        rows=full['rows']
        if witness:
            for case in witness.values():
                k=case['tick']-full['birth']-1
                prefix=rows[k-case['streak']:k]
                a.check(prefix[0]['state']==0 and all(y['net']==9 and y['cue']==case['cue']
                        for y in prefix),'buildup')
                a.check(all(rows[k][f]==case[f] for f in ('state','before','paid','tick','cue'))
                        and rows[k+1]['net']==case['net'],'loss replay')
        out=io.StringIO()
        w=csv.DictWriter(out,fieldnames=FIELDS,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        r.save(g.HERE/f'life-{pool}.csv',out.getvalue(),write)
        summary[str(pool)]=dict(code=code,life=i,genotype_births=len(lives),birth=full['birth'],
            end=full['end'],last=full['at'],decisions=len(rows),
            offspring=sum(y['before']+y['net']>=128 for y in rows),
            losses_after_high=sum(y['cue']==1 and y['net']==-10 and y['state']==6 for y in rows)
            if pool==v.POOL else None,example=witness)
    r.save(g.HERE/'lives.json',summary,write)


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    run(cli.parse_args().write)
