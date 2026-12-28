"""Reproduce the original selected history with a passive serial CPU observer."""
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

require=w.require
SEED,RULE=3957669562,1
SUFFIXES=['','.entry','.0','.1','.2']
FILES=['frame'+suffix for suffix in SUFFIXES+[
    '.check','.entrants','.exits','.focal','.matched','.windows']]+['stdout.txt','stderr.txt']


def customize(cu,level,directory,alternate):
    replace=w.r.opening.replace
    src=replace(cu,cu.read_text(),'__device__ int controller_action(',
        'int pre_adjustment[7]{};\n__device__ int controller_action(')
    src=replace(cu,src,'        if (action == 5) score += gather_offset;',
        '        if (action == 5) score += gather_offset;\n        pre_adjustment[action]=score;')
    cu.write_text(src)
    path=directory.parent/'duplication/world.cpp'
    s=replace(path,'#include <map>\n'+path.read_text(),'#include "spare.hpp"',
              '#include "spare.hpp"\n#include "lineage/natural/observer.hpp"')
    target='    const std::string base=argv[1];'
    s=replace(path,s,target,target+'''
    {
        auto copy=std::make_unique<Arena>(*z);
        auto obs=std::make_unique<observed::Observer>(w,*copy,env,base);
        const auto mutations=copy->w.header()[kMutationCount];
        const auto result=play(*copy,env,14400,384,false,Test{},*obs);
        assert(result.active==480 && result.ticks==14400 && result.decisions==6011141 &&
               result.births==39812 && obs->q.paid==199857 && !result.altered);
        assert(copy->w.header()[kMutationCount]==mutations && !result.changes.point_changes &&
               !result.changes.up_attempts && !result.changes.down_attempts &&
               result.births==obs->audited_births);
        snapshot(*copy,base+".check");
        obs->save(base);
    }
''')
    path.write_text(s)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(folder):
    row,=csv.reader((folder/'stdout.txt').read_text().splitlines())
    row.extend(digest(folder/('frame'+suffix)) for suffix in SUFFIXES)
    require(row==list(map(str,w.reference()[(SEED,RULE)].values())),'historical drift')
    require((folder/'frame.check').read_bytes()==(folder/'frame.0').read_bytes(),'observer drift')
    # The inherited boundary writer emits byte counts to stderr.
    sizes=[(folder/('frame'+s)).stat().st_size for s in ('.check','.entry','.0','.1','.2')]
    require((folder/'stderr.txt').read_text().splitlines()==[f'{n} {n}' for n in sizes],
            'snapshot diagnostic drift')
    return {f:digest(folder/f) for f in FILES}


def simulate(folder,mode):
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Compiled observational build',mode,flush=True)
        result=subprocess.run([exe,folder/'frame'],input=f'{SEED} {RULE}\n',
                              capture_output=True,text=True)
    (folder/'stdout.txt').write_text(result.stdout)
    (folder/'stderr.txt').write_text(result.stderr)
    require(not result.returncode,result.stderr[-1400:])
    result=check(folder)
    print(mode,'verified all historical controls and observed terminal state',result['frame.check'],flush=True)
    return result


def repeat(root):
    root.mkdir()
    a=simulate(root/'main','main')
    b=simulate(root/'alt','alt')
    require(a==b,'builds disagree')
    print('Both CPU builds agree on all files.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    repeat(p.parse_args().out)
