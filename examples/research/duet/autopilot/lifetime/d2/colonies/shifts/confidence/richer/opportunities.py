"""Count actual within-life tolerance and switching, preserving all interrupted events."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
from . import benefit, generate as g
from .. import assay as a, report as r

CHECK = a.check


def codes(items):
    for _,code in items:
        t = a.archive.machine(code, True)
        mask = sum(1<<k for k in a.SIGNS if a.gradient(t,k)==31)
        CHECK(mask in (1,4,5),'sign')
        yield code,mask


def source(groups, repeat):
    root,body=g.driver(repeat).split('void branch(')
    edit=g.g.old.source.n.g.edit
    text=(g.HERE/'watch.cpp').read_text()
    head,step,slot,end=[s.split('\n',1)[1] for s in text.split('// --- ')]
    root += 'using TargetList=std::vector<std::pair<std::string,int>>;\n'
    root += 'std::map<int,TargetList> targets={\n'
    for i,items in groups.items():
        entries=','.join('{"'+z+'",'+str(k)+'}' for z,k in codes(items))
        root += '{'+str(i)+',{'+entries+'}},\n'
    root += '};\n'
    body=edit(body,'    int start=live;',head+'    int start=live;')
    body=edit(body,'    auto initial=stored(pop);',
              '    for(const auto& x:pop) assert(x.energy<=0 || !marked.count(x.g.text()));\n'
              '    auto initial=stored(pop);')
    body=edit(body,'                a.takes+=grab;',step+'                a.takes+=grab;')
    body=edit(body,'                pop[slot]=child;',slot+'                pop[slot]=child;')
    body=edit(body,'    }\n}\nint main(','    }\n'+end+'}\nint main(')
    return root+'void branch('+body


def threshold(t,k,n):
    state=0
    for _ in range(n):
        CHECK(t[state][k][0],'refused gain')
        state=t[state][k][2]
    return state,t[state][k][1]


def analyze(lines,items,export=None):
    tables={j:a.archive.machine(code,True) for j,(_,code) in enumerate(items,1)}
    total=Counter()
    pending,seen,dual={}, {}, {}
    counts={k:Counter() for k in ('one','more')}
    audited=set()
    for line in lines:
        label,*rest=line.split()
        i,*fields=map(int,rest)
        if label=='t':
            born,died,out,live,actions=fields
            CHECK(i not in audited and born==died+out+live and live==-items[i-1][0],'fates')
            total.update(born=born,death=died,displaced=out,live=live,decisions=actions)
            audited.add(i)
            continue
        if label=='l':
            birth,key,slot,tick,n,u,energy,cue,underlying,paid,dst=fields
            t=tables[key]
            k=cue+1
            CHECK(i not in pending and 1<=n<=6 and tick>birth+n and
                  (u,dst)==threshold(t,k,n) and paid==-cue,'loss anchor')
            kind='one' if n==1 else 'more'
            CHECK(a.fork(t,u,k,64)==('switch' if n==1 else 'tolerate'),'effect')
            score=counts[kind]
            score['losses']+=1
            score['inversions']+=int(paid!=underlying)
            event=dict(life=i,birth=birth,table=key,slot=slot,tick=tick,streak=n,
                       before=energy,cue=cue,underlying=underlying,paid=paid,state=u,after=dst)
            if energy<=10:
                score['death']+=1
            else:
                pending[i]=(event,kind)
            continue
        event,kind=pending.pop(i)
        score=counts[kind]
        if label in ('r','c'):
            score['displaced' if label=='r' else 'censored']+=1
            continue
        CHECK(label=='n','observer tag')
        tick,u,energy,cue,underlying,paid,take,net=fields
        t=tables[event['table']]
        CHECK(tick==event['tick']+1 and u==event['after'] and energy==event['before']-10
              and take==t[u][cue+1][0],'next decision')
        if not cue:
            score['blank']+=1
            continue
        k=event['cue']+1
        other=threshold(t,k,2 if kind=='one' else 1)[1]
        alt=t[other][cue+1][0]
        value=9 if paid==cue else -10
        CHECK(take+alt==1 and net==(value if take else -1),'signed response')
        alternative=value if alt else -1
        score.update(signed=1,actual=net,opposite=alternative,difference=net-alternative,
                     retained_food=int(event['cue']==underlying),retained_payment=int(event['cue']==paid),
                     favors_actual=int(net>alternative))
        event.update(next_cue=cue,next_paid=paid,next_hidden=underlying,gather=take,
                     counterfactual_state=other,net=net,alternative=alternative)
        if export is not None:
            export.append(event)
        # Match both opportunities within one sign of one actual cell.
        pair=(i,k)
        if pair not in seen:
            seen[pair]={}
        seen[pair].setdefault(kind,event)
        if len(seen[pair])==2:
            dual[pair]=seen[pair]
    CHECK(not pending and set(tables)==audited,'incomplete')
    for s in counts.values():
        CHECK(s['losses']==sum(s[k] for k in ('death','blank','displaced','censored','signed')),
              'missing opportunity')
    first=min(dual,key=lambda k:(dual[k]['one']['birth'],k)) if dual else None
    return dict(cells=dict(total),episodes={k:dict(v) for k,v in counts.items()},
                dual_lives=len({j for j,k in dual}),example=dual[first] if first else None)


def measure(repeat=False,export=None):
    base=g.HERE/'repeat' if repeat else g.HERE
    groups=benefit.targets(repeat)
    out={}
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'observe.cpp'
        path.write_text(source(groups,repeat))
        exe=g.g.old.BASE.build(path.parent,repeat,path)
        for pool,items in groups.items():
            src=base/'ledger'/f'{pool-pool%32}.txt'
            prefix=f'{pool} '.encode(),f'b {pool} '.encode()
            original=b''.join(line for line in src.read_bytes().splitlines(True) if line.startswith(prefix))
            proc=subprocess.run([exe,str(pool),str(pool+1)],check=True,capture_output=True)
            CHECK(len(original.splitlines())==9 and proc.stdout==original,'changed population')
            logged=[]
            rec=analyze(proc.stderr.decode().splitlines(),items,logged)
            if export is not None:
                export.extend(dict(pool=pool,**event) for event in logged)
            rec.update(ledger_sha256=sha256(original).hexdigest(),
                       observer_sha256=sha256(proc.stderr).hexdigest())
            out[str(pool)]=rec
            print(pool,rec['dual_lives'],[s.get('signed',0) for s in rec['episodes'].values()],flush=True)
    total={k:Counter() for k in ('one','more')}
    for rec in out.values():
        for k,counts in rec['episodes'].items():
            total[k].update(counts)
    return dict(by_pool=out,dual_lives=sum(row['dual_lives'] for row in out.values()),
                episodes={k:dict(v) for k,v in total.items()})


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--repeat',action='store_true')
    cli.add_argument('--write',action='store_true')
    opts=cli.parse_args()
    base=g.HERE/'repeat' if opts.repeat else g.HERE
    r.save(base/'opportunities.json',measure(opts.repeat),opts.write)
