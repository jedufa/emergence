"""Reproduce the exact challenge and log its feasible strand combinations."""
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import subprocess
import sys
import tempfile
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.withdrawal import replay as w


def customize(cu,level,directory,alternate):
    path=directory.parent/'duplication/world.cpp'
    s='#include <map>\n'+path.read_text()
    s=w.r.opening.replace(path,s,'#include "spare.hpp"',
        '#include "spare.hpp"\n#include "lineage/routes/paths.hpp"')
    target='    const std::string base=argv[1];'
    s=w.r.opening.replace(path,s,target,target+'''
    {
        auto a=std::make_unique<Routes>(w);
        auto copy=std::make_unique<Arena>(*z);
        const auto result=play(*copy,env,14400,384,false,Test{},*a);
        assert(result.births==39812 && result.active==480 && result.ticks==14400);
        assert(result.decisions==6011141 && a->q.paid==199857 && a->audited_births==39812);
        snapshot(*copy,base+".check");
        a->save(base+".pairs");
    }
''')
    path.write_text(s)


def run(out,mode):
    out.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        seed,rule=w.CASES[0]
        frame=out/'frame'
        result=subprocess.run([exe,frame],input=f'{seed} {rule}\n',capture_output=True,text=True)
        w.require(result.returncode==0,result.stderr[-1200:])
        row,=csv.reader(result.stdout.splitlines())
        def digest(s):
            return sha256(Path(str(frame)+s).read_bytes()).hexdigest()
        row.extend(map(digest,['','.entry','.0','.1','.2']))
        w.require(row==list(map(str,w.reference()[(seed,rule)].values())),'historical drift')
        w.require(digest('.check')==digest('.0'),'observer changed outcome')
        print(mode,'verified historical controls and observed terminal state',digest('.check'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('main','alt'),default='main')
    a=p.parse_args()
    run(a.out,a.mode)
