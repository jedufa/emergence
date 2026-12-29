"""Read natural birth histories without consuming any random numbers."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from . import draws as d

p,check=d.p,d.check
g=p.g
LABELS=('actual','stay','switch','opposite','gather','refuse')
FIELDS=('pool birth_id born slot food after_gain pause loss_tick energy before '
        'destination next_cue payment_sign took income').split()

DECLARATION=r"""
    struct Watch {
        int id=0,born=0,number=0,gap=0,length=0;
    };
    Watch w[N];
    int serial=0, targets=0;
"""
OBSERVE=r"""
                auto& m=w[j];
                if(m.id && m.number==3) {
                    std::cerr<<"n "<<m.id<<' '<<cue<<' '<<paid<<' '<<grab<<' '<<net<<'\n';
                    m.id=0;
                } else if(m.id && !cue) {
                    if(grab || !m.number || (m.length && m.gap!=m.number)) m.id=0;
                    else {m.gap=m.number; ++m.length;}
                } else if(m.id) {
                    if(!grab || cue!=target_sign || net!=(m.number<2?9:-10)) m.id=0;
                    else if(++m.number==3) {
                        if(!m.length) m.id=0;
                        else std::cerr<<"h "<<m.id<<' '<<m.born<<' '<<j<<' '<<cue<<' '
                                 <<m.gap<<' '<<m.length<<' '<<tick+1<<' '<<x.energy
                                 <<' '<<u<<' '<<dst<<'\n';
                    }
                }
"""
BIRTH=r"""
                ++serial;
                bool selected=gate==1 && child.g.text()==target;
                w[slot]={selected?serial:0,tick+1};
                targets+=selected;
"""


def driver(alt=False):
    a,b=g.driver(alt).split('void branch(')
    a+='\nstd::string target; int target_sign;\n'
    for old,new in [('    int start=live;',DECLARATION+'    int start=live;'),
                    ('                a.takes+=grab;',OBSERVE+'                a.takes+=grab;'),
                    ('                pop[slot]=child;',BIRTH+'                pop[slot]=child;'),
                    ('    }\n}\nint main(','''    }
    if(gate==1) std::cerr<<"total "<<targets<<' '<<serial<<'\\n';
}
int main('''),
                    ('if(argc!=3) return 1;','if(argc!=5) return 1;\n    target=argv[3]; target_sign=std::stoi(argv[4]);')]:
        b=g.edit(b,old,new)
    return a+'void branch('+b


def selected(folder):
    with (folder/'draws.csv').open() as f:
        rows=[(int(x['pool']),x['code']) for x in csv.DictReader(f) if
              x['arm']=='after' and int(x['two_losses'])==1]
    rank=lambda pair:sha256(f'pause-life-v1/{pair[0]}'.encode()).digest()
    for pool,code in sorted(rows,key=rank)[:16]:
        table=p.l.archive.machine(code,True)
        k=next(k for k in (0,2) if all(d.strict(table,k,length)==4 for length in range(1,6)))
        yield pool,code,k-1


def replay(exe,folder,pool,code,sign):
    data=(folder/f'{pool-pool%32}.txt').read_bytes().splitlines(keepends=True)
    ref=b''.join(line for line in data if line.startswith((f'{pool} '.encode(),f'b {pool} '.encode())))
    check(len(ref.splitlines())==9,'ledger slice')
    trial=subprocess.run([exe,str(pool),str(pool+1),code,str(sign)],capture_output=True,check=True)
    check(trial.stdout==ref,'control replay')
    events={}
    total=None
    for line in trial.stderr.decode('ascii').splitlines():
        typ,*values=line.split()
        i,*x=map(int,values)
        if typ=='total':
            check(total is None and len(x)==1 and 0<=i<=x[0],'births')
            total=i
        elif typ=='h':
            check(i not in events and len(x)==9,'newborn')
            events[i]=[pool,i,*x]
        elif typ=='n':
            check(i in events and len(events[i])==11 and len(x)==4,'readout')
            events[i].extend(x)
        else:
            raise ValueError('unknown row')
    check(total is not None and total>=len(events),'denominator')
    return total,[v if len(v)==15 else v+['']*4 for v in events.values()]


def score(x,code,sign,strict=True):
    pool,uid,born,slot,food,after,n,tick,energy,before,dest,cue,paid,took,income=x
    table=p.l.archive.machine(code,True)
    k=food+1
    check(0<=slot<256 and uid>0 and food==sign and after in (1,2) and
          n in range(1,6) and tick==born+3+n and energy==82-n,'history')
    z=d.m.state(table,(k,)*3,(1,1,0),after,n)
    check(z==dest and table[before][k]==(1,z,table[before][k][2]),'transition')
    s=0
    for i in range(3):
        if i==after:
            for _ in range(n):
                check(not table[s][1][0],'blank')
                s=table[s][1][1]
        if i<2:
            check(table[s][k][0],'refused gain')
            s=table[s][k][2]
    check(s==before,'input state')
    keep=after==1
    if strict:
        check(d.m.assay.select(table,z)==(k if keep else 2-k),'policy')
    if cue=='':
        check(paid==took==income=='','missing event')
        return dict(unreached=1)
    check(paid in (-1,1) and cue in (-1,0,1) and table[z][cue+1][0]==took,'decision')
    def net(take):
        return (9 if paid==cue else -10) if take else -1
    check(income==net(took),'payoff')
    if not cue:
        return dict(blank=1)
    same=cue==food
    if strict:
        check(took==int(same==keep),'actual choice')
    return dict(signed=1,actual=income,stay=net(same),switch=net(not same),
                opposite=net(same!=keep),gather=net(True),refuse=-1,good=int(paid==food))


def report(j,write=False):
    folder=g.HERE/p.COHORTS[j]
    chosen=list(selected(folder))
    result={}
    out=io.StringIO()
    w=csv.writer(out,lineterminator='\n')
    w.writerow(FIELDS)
    with TemporaryDirectory() as work:
        source=Path(work)/'watch.cpp'
        source.write_text(driver(bool(j)))
        exe=g.BASE.build(source.parent,bool(j),source)
        for pool,code,sign in chosen:
            total,events=replay(exe,folder,pool,code,sign)
            sums={key:Counter() for key in ('early','late')}
            for x in events:
                sums['early' if x[5]==1 else 'late'].update(score(x,code,sign))
                w.writerow(x)
            result[str(pool)]=dict(code=code,sign=sign,births=total,exposures=len(events),
                                   **{k:dict(v) for k,v in sums.items()})
            print(pool,total,len(events),flush=True)
    g.family.r.save(folder/'living.csv',out.getvalue(),write)
    summary={}
    for label in ('early','late','all'):
        keys=('early','late') if label=='all' else (label,)
        per=[]
        for v in result.values():
            c=Counter()
            for k in keys:
                c.update(v[k])
            per.append(c)
        totals=Counter()
        for row in per:
            totals.update(row)
        contrasts={}
        for name in LABELS[1:]:
            delta=[(r['actual']-r[name])/r['signed'] for r in per if r['signed']]
            contrasts[name]=dict(observed=len(delta),positive=sum(v>0 for v in delta),
                                 negative=sum(v<0 for v in delta),
                                 equal_pool=sum(delta)/len(delta) if delta else None,
                                 per_offer=(totals['actual']-totals[name])/totals['signed']
                                 if totals['signed'] else None)
        summary[label]=dict(**totals,contrasts=contrasts)
    summary['both']=sum(all(x[k].get('signed',0) for k in ('early','late')) for x in result.values())
    g.family.r.save(folder/'living.json',dict(pools=result,summary=summary),write)
    return summary


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--repeat',action='store_true')
    a.add_argument('--write',action='store_true')
    args=a.parse_args()
    res=report(int(args.repeat),args.write)
    print(res['both'],res['all'])
