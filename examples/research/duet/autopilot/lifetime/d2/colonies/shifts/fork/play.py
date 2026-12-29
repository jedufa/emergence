"""Paired first-correction continuations using the mixed population contest engine."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
from .capture import HERE,g,edit,inspect,a,check

SELECTION=HERE.parent/'selection'
RATES=(1,8,0,16)
MEASURES='births death displaced alive family turns returned right payment birth_on_return'.split()


def source():
    head,_=(SELECTION/'contest.cpp').read_text().split('void pair(',1)
    head=edit(head,'9811000000000ULL+16ULL*id+k','9821000000000ULL+64ULL*id+k')
    head=edit(head,'int focal, Word g, int start','int focal, int start')
    a1,a2=head.split('    assert(pop[focal].state==0',1)
    _,a3=a2.split('    std::array<Tag,N> family',1)
    head=a1+'''    pop[focal].state=start;
    bool last_blank=false;
    std::array<Tag,N> family'''+a3
    head=edit(head,'struct Score {','''struct Score {
    int returned=0, right=0, payment=0, birth_on_return=0;''')
    head=edit(head,"<< family << ' ' << turns;", """<< family << ' ' << turns
                  << ' ' << returned << ' ' << right << ' ' << payment << ' ' << birth_on_return;""")
    head=edit(head,'assert(j==focal);','''assert(j==focal);
                if (last_blank && !out.returned) {
                    assert(cue!=0);
                    out.returned=1;
                    out.right=(bool(eat)==(cue==x.sign));
                    out.payment=net;
                    out.birth_on_return=(x.energy+net>=128);
                }
                last_blank=(cue==0);''')
    return head+(HERE/'compare.cpp').read_text()


def compile_at(work,alt=False):
    check(sha256((g.base.HERE/'sim.cpp').read_bytes()).hexdigest()==g.HASH,'changed parent')
    path=work/'copied.cpp'
    path.write_text(source())
    exe=work/'compare'
    subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O2' if alt else '-O3',
                    '-I',g.base.HERE,'-I',SELECTION,path,'-o',exe],check=True)
    return exe


def read_block(raw,idx,arm):
    lines=raw.splitlines()
    check(len(lines)==128,'missing tape')
    result={}
    for i,line in enumerate(lines):
        x,y,k,q,*vals=map(int,line.split())
        check((x,y,k,q)==(idx,arm,i//4,RATES[i%4]),'wrong tape or assignment')
        left,right=[dict(zip(MEASURES,v,strict=True)) for v in (vals[:10],vals[10:])]
        for v in (left,right):
            check(v['death']+v['displaced']+v['alive']==1 and
                  0<=v['alive']<=v['family']<=256 and 0<=v['births']<=v['turns']<=128,
                  'fate or exposure')
            check(0<=v['birth_on_return']<=v['right']<=v['returned']<=1 and
                  (v['payment'] in (-10,-1,6) if v['returned'] else v['payment']==0),
                  'return accounting')
        check(left['returned']==right['returned'],'missing partner')
        if left['returned']:
            d=left['payment']-right['payment']
            check(left['right']+right['right']==1 and abs(d) in (7,9) and
                  (d>0)==bool(left['right']),'choice')
            check(q not in (0,16) or (q==0)==(d>0),'wrong limiting intervention')
        else:
            check(left==right,'effect before blank')
        result[k,q]=left,right
    return result


def produce(records,folder,jobs,alt=False):
    if not 1<=jobs<=8:
        raise ValueError('worker count')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=compile_at(Path(work),alt)
        def one(key):
            idx,arm=key
            raw=subprocess.check_output([exe],input=records[key])
            read_block(raw,idx,arm)
            with (folder/f'{idx}_{arm}.txt').open('xb') as f:
                f.write(raw)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for n,_ in enumerate(pool.map(one,records),1):
                if n%32==0 or n==len(records):
                    print(n,len(records),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--alternate',action='store_true')
    x=p.parse_args()
    produce(inspect(x.capture,wild=a.saved())[0],x.folder,x.jobs,x.alternate)
