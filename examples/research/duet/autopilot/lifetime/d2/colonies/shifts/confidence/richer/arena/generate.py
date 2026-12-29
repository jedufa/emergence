"""Run the registered population contests, preserving the richer branch loop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from .. import generate as g, intervene as v

HERE = Path(__file__).resolve().parent
START, COUNT = 49120294, 256
REGIMES = ('matched', 'exposed', 'slow')
RIVALS = ('parent', 'second_removed', 'identical')
FIELDS = ('arena regime rival ticks focal other energy focal_energy births deaths displaced '
          'focal_births focal_deaths focal_displaced choices gaps flips takes bad shocks dropped excess').split()
check = v.a.check


def codes():
    child = v.selected()
    parent = v.edit(child, 0, True, 2, 6)
    removed = v.edit(child, 2, True, 6, 2)
    for code in (parent, removed, child):
        v.a.archive.machine(code, True)
    return parent, removed, child


SETUP = r"""
void branch(int id,const Colony& initial_slots,int noise,int pair,const Genome* tables) {
    const int enabled=1, start=N;
    int live=N, focal_born=0, focal_died=0, focal_out=0;
    Colony pop=initial_slots;
    for (auto& x:pop) x.g=tables[x.focal?2:pair];
"""

END = r"""
        int focal=0, total=0, focal_energy=0;
        for(const auto& x:pop) if(x.energy>0) {
            ++total;
            focal+=x.focal;
            focal_energy+=x.focal*x.energy;
            assert(x.g.code==tables[x.focal?2:pair].code);
        }
        assert(total==live && focal==N/2+focal_born-focal_died-focal_out);
        assert(!a.edits && !b.proposed);
        std::cout<<id<<' '<<noise<<' '<<pair<<' '<<tick<<' '<<focal<<' '<<live-focal
                 <<' '<<finish<<' '<<focal_energy<<' '<<a.born<<' '<<a.died<<' '<<a.replaced
                 <<' '<<focal_born<<' '<<focal_died<<' '<<focal_out
                 <<' '<<a.choices<<' '<<a.gaps<<' '<<a.flips<<' '<<a.takes<<' '<<a.bad
                 <<' '<<b.changes<<' '<<b.dropped<<' '<<b.excess<<'\n';
    }
}
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    const std::string source[]={TABLES};
    Genome tables[3];
    for (int i=0;i<3;++i) {
        assert(source[i].size()==56);
        for(int j=0;j<56;++j) tables[i].code[j]=source[i][j]-'0';
        assert(tables[i].text()==source[i]);
    }
    for(int id=std::stoi(argv[1]);id<std::stoi(argv[2]);++id) {
        Random slots(48123700000ULL+id), newborn(57316300000ULL+id);
        Colony initial{};
        for(int j=0;j<N;++j) {
            initial[j].focal=j<N/2;
            initial[j].sign=2*newborn(2)-1;
            initial[j].rule=newborn(2);
        }
        for(int j=N-1;j>0;--j) std::swap(initial[j].focal,initial[slots(j+1)].focal);
        for(int noise:{0,1,2}) for(int pair:{0,1,2})
            branch(id,initial,noise,pair,tables);
    }
    return std::cout.flush()?0:1;
}
"""


def driver(alt=False):
    edit = g.g.old.source.n.g.edit
    header, body = g.driver(alt).split('void branch(')
    header = edit(header, 'bool first=false;', 'bool focal=false;')
    # Keep the original resource, decision, energy and slot scheduling code.
    body = body[body.index('    auto initial=stored(pop);'):body.index('        Random rank(')]
    for old, new in (
            (', mut(33121700000ULL+id)', ''),
            ('{16384,65536,262144}', '{8192}'),
            ('++a.died;', '++a.died; focal_died+=x.focal;'),
            ('++a.replaced;', '++a.replaced; focal_out+=pop[slot].focal;'),
            ('''                auto g=x.g;
                if(mut(4)==0) {
                    ++b.proposed;
                    a.edits+=g.flip(mut(168));
                }
                kids.push_back({g,2*signs(2)-1,signs(2)});''',
             '''                focal_born+=x.focal;
                kids.push_back({x.g,2*signs(2)-1,signs(2),0,64,0,x.focal});''')):
        body = edit(body, old, new)
    return header + SETUP + body + edit(END, 'TABLES', ','.join('"'+x+'"' for x in codes()))


def run(alt, count):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'arena.cpp'
        path.write_text(driver(alt))
        exe = g.g.old.BASE.build(path.parent, alt, path)
        return subprocess.check_output([exe, str(START), str(START+count)])


def paired(count=COUNT, workers=2):
    check(1 <= count <= COUNT and workers in (1, 2), 'scope')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        same, alternate = [job.result() for job in
                           [pool.submit(run, alt, count) for alt in (False, True)]]
    check(same == alternate, 'alternate build mismatch')
    rows = []
    for line in same.decode('ascii').splitlines():
        arena, regime, rival, *values = map(int, line.split())
        check(0 <= regime < 3 and 0 <= rival < 3, 'treatment')
        rows.append((arena, REGIMES[regime], RIVALS[rival], *values))
    expected = [(i, s, p) for i in range(START, START+count) for s in REGIMES for p in RIVALS]
    check([x[:3] for x in rows] == expected and all(len(x)==len(FIELDS) for x in rows), 'coverage')
    return ','.join(FIELDS)+'\n'+''.join(','.join(map(str, row))+'\n' for row in rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write', action='store_true')
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    csv = paired(workers=args.workers)
    v.r.save(HERE/'terminal.csv', csv, args.write)
    print(len(csv.splitlines())-1, 'matched rows, both builds', sha256(csv.encode()).hexdigest())
