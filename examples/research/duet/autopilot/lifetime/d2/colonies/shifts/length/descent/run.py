"""Reconstruct the normal warmup and the two selected active branch histories."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from .. import generate as source
from ...theory.rules import check
from ...confirmation.generate import edit

HERE=Path(__file__).resolve().parent
POOLS=(9000263,9000409)


def driver():
    # The independent SPLIT expression computes identical action payments.
    warm,body=('#define SPLIT\n'+source.driver(False)).split('// Compiled after the four-state source.')
    body=edit(body,'using Colony=std::array<Rich,N>;', '''using Colony=std::array<Rich,N>;
#include "watch.hpp"''')
    body=edit(body,'auto initial=stored(pop);',
              'descent::Recorder rec(id,pop); auto initial=stored(pop);')
    body=edit(body,'kids.clear();','kids.clear(); rec.start();')
    body=edit(body,'x.energy+=net;',
              'rec.act(tick+1,j,x,cue,grab,net,dst); x.energy+=net;')
    body=edit(body,'++a.died;', "rec.remove(tick+1,j,'D'); ++a.died;")
    body=edit(body,'kids.push_back({g,2*signs(2)-1,signs(2)});',
              'kids.push_back({g,2*signs(2)-1,signs(2)}); rec.birth(tick+1,j,kids.back());')
    body=edit(body,'pop[slot]=child;','rec.place(tick+1,slot); pop[slot]=child;')
    body=edit(body,'}\n}\nint main','}\n    rec.finish(pop);\n}\nint main')
    body=edit(body,'for(int enabled:{0,1})','for(int enabled:{1})')
    return warm+'// Compiled after the four-state source.'+body


def archive(folder,i):
    data=(folder/f'{i-i%8}.txt').read_bytes().splitlines(keepends=True)
    records=[s for s in data if s.startswith((f'{i} 1 1 '.encode(),f'b {i} 0 1 '.encode()))]
    check(len(records)==6,'expected three warm and three active lines')
    return b''.join(records)


def selection(path):
    from .observe import read_nodes
    from .prior import history
    nodes=read_nodes(path)
    ids={node.id for node in nodes.values() if node.label>=0}
    for node in nodes.values():
        if node.id!=node.root:
            continue
        j=node.id
        line=[]
        while j:
            line.append(nodes[j])
            j=nodes[j].parent
        start=history(line[::-1])
        if 0<start['continuous_once']<node.born:
            ids.add(start['once_id'])
    return sorted(ids)


def replay(work,ledger):
    src=work/'replay.cpp'
    src.write_text(driver())
    exe=work/'replay'
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3','-I',HERE,
                    src,'-o',exe],check=True)
    for i in POOLS:
        focus=work/f'{i}.watch'
        focus.unlink(missing_ok=True)
        args=[exe,str(i),str(i+1)]
        actual=subprocess.check_output(args,cwd=work)
        check(actual==archive(ledger,i),f'ledger mismatch {i}')
        paths=[work/f'{i}.{suffix}' for suffix in ('entries','events','path','residents','totals')]
        before=[sha256(p.read_bytes()).digest() for p in paths]
        ids=selection(work/f'{i}.path')
        focus.write_text(''.join(f'{j}\n' for j in ids))
        check(subprocess.check_output(args,cwd=work)==actual,'descendant ledger')
        check([sha256(p.read_bytes()).digest() for p in paths]==before,'trace drift')
        (work/f'{i}.ledger').write_bytes(actual)
        print(i,sha256(actual).hexdigest(),flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--ledger',type=Path,default=source.HERE/'ledger')
    parser.add_argument('--work',type=Path)
    parser.add_argument('--stage',choices=('all','replay','analyze'),default='all')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work=(args.work or Path(tmp)).resolve()
        work.mkdir(parents=True,exist_ok=True)
        if args.stage!='analyze':
            replay(work,args.ledger)
        if args.stage!='replay':
            from .analysis import report
            report(work,args.ledger,args.write)


if __name__=='__main__':
    main()
