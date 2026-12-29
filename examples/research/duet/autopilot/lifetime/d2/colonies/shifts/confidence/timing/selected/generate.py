"""Resume the actual end-of-run uniform draw in the timing ecology."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from .. import families as f, generate as g, populations as p
from ..exposure import ref

POOL=13000136
START=57000000
BLOCK=2048
HERE=Path(__file__).resolve().parent
CODE='14141403520705035222420025355643502127525603454002542076'
FIELDS=['variant' if x=='reset' else x for x in f.FIELDS[:13]]+[
    'gap_site','gain_site','resident_gap','resident_gain','gains','losses','wait','net']
SLOTS='pool slot sign rule state energy gap pause tagged code'.split()

MAIN=r"""
int main(int argc,char** argv) {
    if(argc!=4) return 1;
    const int pool=13000136;
    const int base=std::stoi(argv[1]), count=std::stoi(argv[2]);
    auto [pop,live]=simulate(pool,1,1);
    for(int gate:{0,1}) branch(pool,pop,live,gate,1);
    int slot=-1, rank=0;
    std::ofstream saved("population.txt");
    for(int j=0;j<N;++j) {
        const auto& x=endpoint[j];
        assert(!x.tag && !x.founder);
        if(x.energy>0 && rank++==255) slot=j;
        saved<<pool<<' '<<j<<' '<<x.sign<<' '<<x.rule<<' '<<x.state<<' '
             <<x.energy<<' '<<x.gap<<' '<<x.pause<<' '<<(j==slot)<<' '<<x.g.text()<<'\n';
    }
    saved.close();
    assert(saved.good() && rank==alive_at_split && slot>=0 && endpoint[slot].g.text()==argv[3]);
    std::ofstream out("futures.txt");
    for(int id=base;id<base+count;++id)
        for(int gate:{0,1}) for(int edit=0;edit<4;++edit)
            future(id,gate,edit,slot,pool,out);
    out.close();
    return out.good() && std::cout.flush() ? 0 : 1;
}
"""


def driver(alt=False):
    edit=g.edit
    source=f.driver(alt)
    intro=source.split('void branch(')[0]
    branch='void branch('+g.driver(alt).split('void branch(')[1].split('int main(')[0]
    branch=edit(branch,'        Random rank(','''        if(gate==1 && cut==begin_tick) {
            assert(tick==begin_tick);
            endpoint=pop;
            alive_at_split=live;
        }
        Random rank(''')
    future='void future('+source.split('void future(')[1].split('int main(')[0]
    i=future.index('                    if(u==strong')
    j=future.index('                    gains+=',i)
    future=future[:i]+'''                    if(u==2 && !cue && !grab) {
                        ++visits; founder_visits+=x.founder;
                    }
                    if(u==4 && cue==-1 && net>0) {
                        ++gain_visits; founder_gain+=x.founder;
                    }
'''+future[j:]
    for old,new in [
        ('bool reset, int slot, int site, int strong,','int variant, int slot,'),
        ('int visits=0, founder_visits=0,','int visits=0, founder_visits=0, gain_visits=0, founder_gain=0,'),
        ('pop[slot].g.code[site]=reset?0:strong;', '''
    for(int bit=0;bit<2;++bit) if(variant&(1<<bit)) {
        auto& table=pop[slot].g;
        const int address=bit?100:67;
        assert(table.code[address/3]==0);
        const bool changed=table.flip(address);
        assert(changed && table.code[address/3]==2);
    }'''),
        ('family.write(out,id,reset,tick);','family.write(out,id,variant,tick);'),
        ("<<visits<<' '<<founder_visits", "<<visits<<' '<<gain_visits<<' '<<founder_visits<<' '<<founder_gain")]:
        future=edit(future,old,new)
    return intro+branch+future+MAIN


def chunk(folder,b,cross=False,*,build=driver,start=START,fields=FIELDS):
    alt=bool(b//2)^cross
    with TemporaryDirectory() as work:
        source=Path(work)/'selection.cpp'
        source.write_text(build(alt))
        exe=g.BASE.build(source.parent,alt,source)
        trial=subprocess.check_output([exe,str(start+b*BLOCK),str(BLOCK),CODE],cwd=work)
        expected,_=ref(g.HERE/'first',POOL)
        p.check(trial==expected,'replay mismatch')
        path=folder/f'futures-{b}.csv'
        data=(source.parent/'futures.txt').read_text().replace(' ',',')
        p.check(len(data.splitlines())==8*BLOCK,'incomplete')
        with path.open('x') as out:
            out.write(','.join(fields)+'\n'+data)
        print(path.name,sha256(path.read_bytes()).hexdigest(),flush=True)
        return (source.parent/'population.txt').read_text().replace(' ',',')


def run(folder,cross=False,jobs=2,**options):
    if jobs not in (1,2,3,4):
        raise ValueError('workers')
    folder.mkdir()
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        data=[x.result() for x in [ex.submit(chunk,folder,b,cross,**options) for b in range(4)]]
    p.check(len(set(data))==1,'starting population')
    (folder/'population.csv').write_text(','.join(SLOTS)+'\n'+data[0])


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',type=Path)
    a.add_argument('--cross',action='store_true')
    a.add_argument('--jobs',type=int,default=2)
    run(**vars(a.parse_args()))
