"""Resume two selected endpoint populations with one marked resident in each."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from .. import ancestry, generate as rich, hold
from ..fork import generate as original
from ... import report as r

HERE = Path(__file__).resolve().parent
POOLS = (12000095, 12100096)
START, COUNT = 50180512, 2048
TICK, SPAN = 262144, 1791
SLOTS = 'pool slot sign rule state energy gap first tagged code'.split()
FIELDS = ['pool','id','reset',*original.FIELDS[2:]]
check = r.a.check


def reference(pool):
    base = rich.HERE if pool == POOLS[0] else rich.HERE/'repeat'
    return ancestry._rows(base/'ledger', pool)


def selection(pool):
    rec = json.loads((rich.HERE/'hold.json').read_text())[str(pool)]
    code = rec['code']
    witness = hold.p.order.search(code)
    check(witness == rec['witness'], 'recorded history')
    site, bits, modes = hold.variants(pool,code,witness)
    check((site,bits) == (rec['site'], rec['bit_changes']), 'retention edit')
    strong = witness['states'][0]
    for name,v in [('retain',strong),('reset',0)]:
        other = code[:site]+str(v)+code[site+1:]
        check(r.a.archive.machine(other, True) == modes[name], 'variant table')
    return code, site, strong


MAIN = r"""
void future(int id, bool reset, int slot, int site, int strong,
            int pool, std::ostream& out) {
    const int enabled=1, noise=1, cut=begin_tick+1791;
    int live=alive_at_split;
    const int start=live;
    Colony pop=endpoint;
    Family family;
    pop[slot].tag=true;
    pop[slot].g.code[site]=reset?0:strong;
    family.verify(pop);
    SETUP
    LOOP
    family.verify(pop);
    assert(tick==cut || !family.members);
    out<<pool<<' ';
    family.write(out,id,reset,tick);
}

int main(int argc,char** argv) {
    if(argc!=7) return 1;
    int pool=std::stoi(argv[1]), base=std::stoi(argv[2]), count=std::stoi(argv[3]);
    std::string code=argv[4];
    int site=std::stoi(argv[5]), strong=std::stoi(argv[6]);
    assert(site==10+6*strong && code.size()==56 && strong>=1 && strong<=7);
    auto [pop,live]=simulate(pool,1,1);
    for(int noise:{0,1}) branch(pool,pop,live,noise,1);
    int slot=-1;
    std::ofstream saved("population.txt");
    for(int j=0;j<N;++j) {
        const auto& x=endpoint[j];
        assert(!x.tag);
        if(slot<0 && x.energy>0 && x.g.text()==code) slot=j;
        saved<<pool<<' '<<j<<' '<<x.sign<<' '<<x.rule<<' '<<x.state<<' '
             <<x.energy<<' '<<x.gap<<' '<<x.first<<' '<<(j==slot)<<' '<<x.g.text()<<'\n';
    }
    saved.close();
    assert(saved.good() && slot>=0 && alive_at_split>0);
    std::ofstream out("futures.txt");
    for(int id=base;id<base+count;++id)
        for(bool reset:{false,true}) future(id,reset,slot,site,strong,pool,out);
    out.close();
    return out.good() && std::cout.flush() ? 0 : 1;
}
"""


def driver(alt=False):
    edit = rich.g.old.source.n.g.edit
    header, rest = rich.driver(alt).split('void branch(')
    header = edit(header, 'bool first=false;', 'bool first=false, tag=false;')
    # Reuse the neutral label accounting from the earlier newborn study.
    monitor = (original.HERE/'watch.hpp').read_text()
    family = monitor[monitor.index('struct Family {'):monitor.index('Family original_family;')]
    header += ('\n#include <fstream>\n#include <tuple>\nconstexpr int begin_tick=262144;\n'
               'Colony endpoint; int alive_at_split=0;\n')+family
    branch = 'void branch('+rest.split('int main(')[0]
    i = branch.index('    auto initial=stored(pop);')
    j = branch.index('    for (int cut:',i)
    k = branch.index('        for (;tick<cut && live;++tick)',j)
    stop = branch.index('        Random rank(',k)
    setup = edit(branch[i:j], 'int tick=0;', 'int tick=begin_tick;')
    loop = branch[k:stop]
    for old,new in [
        ('tick<cut && live;', 'tick<cut && live && family.members;'),
        ('++a.died;', '++a.died; family.died+=x.tag;'),
        ('++a.replaced;', '++a.replaced; family.removed+=pop[slot].tag;'),
        ('kids.push_back({g,2*signs(2)-1,signs(2)});',
         '''kids.push_back({g,2*signs(2)-1,signs(2)});
                kids.back().tag=x.tag;
                family.born+=x.tag;
                family.changes+=x.tag && x.g.code!=g.code;'''),
        ('live=N-int(free.size());','live=N-int(free.size()); family.finish(tick+1);')
    ]:
        loop = edit(loop,old,new)
    branch = edit(branch,'        Random rank(','''        if(noise==1 && cut==begin_tick) {
            assert(tick==begin_tick);
            endpoint=pop;
            alive_at_split=live;
        }
        Random rank(''')
    return header+branch+edit(edit(MAIN,'    SETUP',setup),'    LOOP',loop)


def run(alt, count, choices):
    slots, rows = [], []
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'gaps.cpp'
        path.write_text(driver(alt))
        exe = rich.g.old.BASE.build(path.parent,alt,path)
        for j,pool in enumerate(POOLS):
            args = [pool, START+j*COUNT, count, *choices[pool]]
            data = subprocess.check_output([exe,*map(str,args)], cwd=work)
            check(data == reference(pool), 'ledger mismatch '+str(pool))
            slots.append((path.parent/'population.txt').read_bytes())
            rows.append((path.parent/'futures.txt').read_bytes())
    return b''.join(slots), b''.join(rows)


def paired(workers=2,count=COUNT):
    check(workers in (1,2) and 0<=count<=COUNT,'scope')
    choices = {pool:selection(pool) for pool in POOLS}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(run,alt,count,choices) for alt in (False,True)]
        regular,alternate = [x.result() for x in jobs]
    check(regular==alternate,'alternate output mismatch')
    return [','.join(fields)+'\n'+raw.decode('ascii').replace(' ',',')
            for fields,raw in zip((SLOTS,FIELDS),regular,strict=True)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    args = cli.parse_args()
    for name,data in zip(('population','futures'),paired(args.workers),strict=True):
        r.save(HERE/f'{name}.csv',data,args.write)
        print(name,len(data.splitlines())-1,sha256(data.encode()).hexdigest())
