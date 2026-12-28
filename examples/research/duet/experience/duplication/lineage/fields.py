"""Split inherited row-2 marks on four fixed, previously tested fields."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.withdrawal import follow as f
w=f.w
FIELDS=w.FIELDS[:4]
KINDS=['third','complement','sensor','links']


def customize(cu,level,directory,alternate):
    path=directory.parent/'duplication/world.cpp'
    target="    return std::cout.flush() ? 0 : 1;"
    code="""
    unsigned field;
    while (std::cin>>field) {
        const Habitat next(field,interleaved,2,limit,60);
        for (int kind=1;kind<=4;++kind) {
            auto sub=std::make_unique<Spare>(w);
            long removed=0;
            for (int j=0;j<kCapacity;++j) if (z->w.alive(j))
                for (auto& side:sub->family[j].side) {
                    for (int k=0;k<int(side.size());++k) {
                        bool third=k>=length(2) && k<length(3);
                        bool keep=kind==1 ? third : kind==2 ? !third :
                                  kind==3 ? k==input(2) : third && k!=input(2);
                        if (!keep) side.reset(k);
                    }
                    removed+=side.count();
                }
            std::cout<<seed<<','<<mode<<','<<field<<','<<kind<<','<<removed;
            trial(*z,*sub,next,2,base+"."+std::to_string(field)+"."+std::to_string(kind),removed);
            std::cout<<'\\n';
        }
    }
"""
    path.write_text(w.r.opening.replace(path,path.read_text(),target,code+target))


def run(out,mode):
    out.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Built fields',mode,flush=True)
        frame=out/'frame'
        result=subprocess.run([exe,frame],input=' '.join(map(str,[*w.CASES[0],*FIELDS]))+'\n',
                              capture_output=True,text=True)
        (out/'stdout.txt').write_text(result.stdout)
        (out/'stderr.txt').write_text(result.stderr)
        w.require(result.returncode==0,result.stderr[-2000:])
        first,*rows=csv.reader(result.stdout.splitlines())
        def digest(s):
            return sha256(Path(str(frame)+s).read_bytes()).hexdigest()
        first.extend(map(digest,['','.entry','.0','.1','.2']))
        w.require(first==list(map(str,w.reference()[w.CASES[0]].values())), 'historical source drift')
        historic={}
        with (HERE.parent/'withdrawal/follow.csv').open() as h:
            for a in csv.DictReader(h):
                if int(a['field']) in FIELDS and int(a['arm']) in (3,4):
                    historic[(int(a['field']),int(a['arm'])-2)]=list(a.values())[4:]
        w.require(len(rows)==16,'missing condition')
        for r in rows:
            field,kind=map(int,r[2:4])
            r.append(digest('.'+r[2]+'.'+r[3]+'.2'))
            if kind<=2:
                w.require(r[4:]==historic[field,kind], 'historical field control drift')
            r[3]=KINDS[kind-1]
        (out/'fields.csv').write_bytes(w.a.encode(
            ['seed','mode','field','treatment','entries',*w.r.MEASURES,'sha256'],rows))
        print('Verified all historical controls',mode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    a=p.parse_args()
    run(a.out,a.mode)
