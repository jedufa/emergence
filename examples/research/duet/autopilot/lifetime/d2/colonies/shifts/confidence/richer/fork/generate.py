"""Trace the actual birth, then simulate paired futures from the frozen state."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from .. import generate as g, ancestry
from ... import report as r

HERE = Path(__file__).resolve().parent
POOL, BIRTH, PARENT, TICK, HORIZON = 12000095, 594928, 594705, 260353, 262144
START, COUNT = 50160512, 4096
FIELDS = 'id reverted ticks terminal peak peak_tick steps births deaths displaced edited'.split()
SLOTS = 'slot person sign rule state energy gap first tagged code'.split()
check = r.a.check

# Use the standard seven seeded streams in copied futures. The one no-reset
# check restores their exact states instead, including all draws to date.
CLONE = r"""
void future(int id, bool reverted, bool resume, std::ostream& out) {
    const int enabled=1, noise=1, cut=end_tick;
    const auto& frame=anchor_frame.value();
    int live=frame.live;
    const int start=live;
    Colony pop=frame.pop;
    int serial=frame.serial;
    Family family;
    if(reverted) {
        assert(!resume && pop[focal].g.text()==new_table);
        bool changed=pop[focal].g.flip(target_bit);
        assert(changed && pop[focal].g.text()==source_table);
    }
    family.verify(pop);
    SETUP
    if(resume) {
        const auto& rng=frame.random;
        food=rng.food; space=rng.space; mut=rng.mut; signs=rng.signs;
        modes=rng.modes; other=rng.other; length=rng.length;
    }
    LOOP
    family.verify(pop);
    assert(tick==cut || !family.members);
    if(resume) {
        assert(!reverted && tick==end_tick);
        match({pop,live,serial,{food,space,mut,signs,modes,other,length}},family);
    }
    family.write(out,id,reverted,tick);
}

int main(int argc,char** argv) {
    if(argc!=3) return 1;
    auto [pop,live]=simulate(pool_id,1,1);
    for(int noise:{0,1}) branch(pool_id,pop,live,noise,1);
    assert(anchor_frame && reference);
    std::ofstream out("futures.txt");
    future(pool_id,false,true,out);
    for(int id=std::stoi(argv[1]);id<std::stoi(argv[2]);++id)
        for(bool revert:{false,true}) future(id,revert,false,out);
    out.close();
    return out.good() && std::cout.flush() ? 0 : 1;
}
"""


def driver(alt=False):
    edit = g.g.old.source.n.g.edit
    header, rest = g.driver(alt).split('void branch(')
    header = edit(header, 'bool first=false;', 'bool first=false, tag=false; int person=-1;')
    header += (HERE/'watch.hpp').read_text()
    branch = 'void branch('+rest.split('int main(')[0]
    for old, new in [
        ('    int start=live;', '    int start=live, serial=0;\n    Family family;'),
        ('#ifdef EARLY', '        if(pop[j].energy>0) pop[j].person=serial++;\n#ifdef EARLY'),
        ('    auto initial=stored(pop);', '    assert(serial==start);\n    auto initial=stored(pop);'),
        ('++a.died;', '++a.died; family.died+=x.tag;'),
        ('++a.replaced;', '++a.replaced; family.removed+=pop[slot].tag;'),
        ('kids.push_back({g,2*signs(2)-1,signs(2)});',
         '''kids.push_back({g,2*signs(2)-1,signs(2)});
                birth(x,kids.back(),serial,tick+1,noise==1,family);'''),
        ('            live=N-int(free.size());',
         '''            live=N-int(free.size());
            if(noise==1 && tick>=begin_tick) family.finish(tick+1);'''),
    ]:
        branch = edit(branch, old, new)
    # Copy the instrumented tick loop including original payment, mutation,
    # death and replacement logic. Only the stop rule and start time differ.
    i = branch.index('    auto initial=stored(pop);')
    j = branch.index('    for (int cut:', i)
    k = branch.index('        for (;tick<cut && live;++tick)', j)
    stop = branch.index('        Random rank(', k)
    setup = edit(branch[i:j], 'int tick=0;', 'int tick=begin_tick;')
    loop = edit(branch[k:stop], 'tick<cut && live;', 'tick<cut && live && family.members;')
    clone = edit(edit(CLONE, '    SETUP', setup), '    LOOP', loop)
    # Keep the original continuation running with untouched random streams.
    marker = '            if(noise==1 && tick>=begin_tick) family.finish(tick+1);'
    branch = edit(branch, marker, marker+'''
            if(noise==1 && tick+1==begin_tick)
                capture({pop,live,serial,{food,space,mut,signs,modes,other,length}});
            if(noise==1 && tick+1==end_tick) {
                reference=Frame{pop,live,serial,{food,space,mut,signs,modes,other,length}};
                family.verify(pop);
                original_family=family;
            }''')
    return header+branch+clone


def run(alt=False, count=COUNT):
    check(0 <= count <= COUNT, 'seed count')
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'fork.cpp'
        path.write_text(driver(alt))
        exe = g.g.old.BASE.build(path.parent, alt, path)
        raw = subprocess.check_output([exe, str(START), str(START+count)], cwd=work)
        expected = ancestry._rows(g.HERE/'ledger', POOL)
        check(raw == expected, 'reference ledger')
        return raw, (path.parent/'population.txt').read_bytes(), (path.parent/'futures.txt').read_bytes()


def paired(count=COUNT, workers=2):
    check(workers in (1, 2), 'workers')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(run, alt, count) for alt in (False, True)]
        standard, alternate = [job.result() for job in jobs]
    check(standard == alternate, 'compiler or alternate build mismatch')
    ledger, slots, rows = standard
    def csv(fields, content):
        return ','.join(fields)+'\n'+content.decode('ascii').replace(' ', ',')
    first, rest = rows.split(b'\n',1)
    return (sha256(ledger).hexdigest(), csv(SLOTS, slots), csv(FIELDS, first+b'\n'),
            csv(FIELDS, rest))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    args = cli.parse_args()
    digest, slots, actual, pairs = paired(workers=args.workers)
    record = json.loads((g.HERE/f'ancestry-{POOL}.json').read_text())['ancestry']
    check(digest == record['ledger_sha256'], 'ancestral ledger')
    for name, value in (('population',slots),('original',actual),('futures',pairs)):
        r.save(HERE/f'{name}.csv',value,args.write)
        print(name,len(value.splitlines())-1,sha256(value.encode()).hexdigest())
