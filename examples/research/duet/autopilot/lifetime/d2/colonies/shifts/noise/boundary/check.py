"""Compare complete live states at the handoff and exhaust the two arithmetic paths."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from .. import generate as n
from ...length import generate as l
from ...length.repeat import run as r
from ...length.coverage import generate as k
from ...census import check

HERE=Path(__file__).resolve().parent
LIMIT='    auto initial=stored(pop);'
OUTPUT=r"""
    assert(start==live);
    for (int j=0;j<N;++j) {
        const auto& z=pop[j];
        if(z.energy<=0) continue;
        std::cout<<"w "<<id<<' '<<j<<' '<<z.sign<<' '<<z.rule<<' '<<z.state
                 <<' '<<z.energy<<' '<<int(z.gap)<<' '<<z.g.text()<<'\n';
    }
}
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    for(int id=std::stoi(argv[1]);id<std::stoi(argv[2]);++id) {
        auto [pop,live]=simulate(id,1,1);
        branch(id,pop,live,0,1);
    }
    return std::cout.flush()?0:1;
}
"""


def prefix(text):
    check(text.count(LIMIT)==1,'handoff changed')
    return text.split(LIMIT)[0]


def verify_arithmetic(work):
    part=(n.HERE/'continue.cpp').read_text().split('#ifndef SPLIT')[1].split('#endif')[0]
    normal,second=part.split('#else')
    # One-hot destination labels expose any difference in address or masking.
    source=(HERE/'verify.cpp').read_text().replace('/*NORMAL*/',normal).replace('/*SPLIT*/',second)
    path=work/'steps.cpp'
    path.write_text(source)
    binary=n.g.base.build(work,False,path)
    return int(subprocess.check_output([binary]))


def report(jobs=2,per=512):
    check(1<=jobs<=8 and 1<=per<=512,'range')
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        ncases=verify_arithmetic(root)
        executables=[]
        for early in (False,True):
            common=prefix(n.driver(early))
            for src in (l.driver(early),k.driver() if early else l.driver(early)):
                short=prefix(src).replace('int gap=0;', 'bool gap=false;')
                check(common==short,'different copying path')
            path=root/'snapshot.cpp'
            path.write_text(common+OUTPUT)
            executables.append(n.g.base.build(root,early,path))
        def compare(pair):
            low,high=pair
            data=[subprocess.check_output([exe,str(low),str(high)]) for exe in executables]
            check(data[0]==data[1],f'private state differs at {low}')
            ticks=data[0].splitlines()
            observed=[line.split() for line in ticks if line.startswith(b'w ')]
            check(len(ticks)==len(observed)+3*(high-low),'snapshot count')
            alive=sum(int(line.split(None,6)[5]) for line in ticks
                      if not line.startswith(b'w ') and line.split(None,4)[3]==b'65536')
            check(len(observed)==alive,'population missing')
            return data[0],alive,sum(x[7]==b'1' and x[4]==b'1' for x in observed)
        summary={}
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for start in (n.START,l.START,r.IDS.start):
                pairs=[(i,min(i+8,start+per)) for i in range(start,start+per,8)]
                total=changed=0
                digest=sha256()
                for index,(payload,live,pending) in enumerate(pool.map(compare,pairs)):
                    digest.update(payload)
                    total+=live
                    changed+=pending
                    if index%16==15:
                        print(start,index+1,len(pairs),file=sys.stderr,flush=True)
                summary[start]=dict(origins=per,living=total,normalized=changed,
                                    sha256=digest.hexdigest())
        return dict(cases=ncases,groups=summary)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--per',type=int,default=512)
    x=p.parse_args()
    print(json.dumps(report(x.jobs,x.per),indent=2))
