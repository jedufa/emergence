"""Reopen the original community immediately after each birth in the plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from ... import generate as base

HERE=Path(__file__).resolve().parent
BIRTHS=(668711,675435)
TICKS=(254687,257217)
STARTS=(59000000,59100000)
CHILDREN=('14141403520701404222420421355653502127525603474002142162',
          '14141403520301404222420421355653502127525603430002542142')
COUNT=4096
FIELDS=[*base.FIELDS[:13],'site','resident_site','gains','losses','wait','net']
check=base.p.check

MAIN=r"""
int main(int argc,char** argv) {
    if(argc!=2) return 1;
    const int pool=13000136, first=std::stoi(argv[1]);
    auto [pop,live]=simulate(pool,1,1);
    for(int gate:{0,1}) branch(pool,pop,live,gate,1);
    int slot=-1;
    std::ofstream saved("population.txt");
    for(int j=0;j<N;++j) {
        const auto& x=endpoint[j];
        if(x.tag) {
            assert(slot<0 && x.g.text()==child && x.energy==64 && x.state==0);
            slot=j;
        }
        saved<<pool<<' '<<j<<' '<<x.sign<<' '<<x.rule<<' '<<x.state<<' '
             <<x.energy<<' '<<x.gap<<' '<<x.pause<<' '<<x.tag<<' '<<x.g.text()<<'\n';
    }
    saved.close();
    assert(saved.good() && slot>=0 && alive_at_split>0);
    std::ofstream out("futures.txt");
    for(int id=first;id<first+4096;++id)
        for(int variant:{0,1}) future(id,1,variant,slot,pool,out);
    out.close();
    return out.good() && std::cout.flush() ? 0 : 1;
}
"""


def driver(index,alt):
    edit=base.g.edit
    code=base.driver(alt).split('int main(')[0]
    intro,rest=code.split('void branch(')
    branch,body=('void branch('+rest).split('void future(')
    future='void future('+body
    intro=edit(intro,'constexpr int begin_tick=262144;',f'''
constexpr int begin_tick={TICKS[index]}, target_birth={BIRTHS[index]};
const std::string child="{CHILDREN[index]}";
const std::string parent=child.substr(0,36)+"0"+child.substr(37);''')
    i=branch.index('        if(gate==1 && cut==begin_tick)')
    j=branch.index('        Random rank(',i)
    branch=branch[:i]+branch[j:]
    branch=edit(branch,'kids.push_back({g,2*signs(2)-1,signs(2)});','''
                kids.push_back({g,2*signs(2)-1,signs(2)});
                if(gate==1 && a.born==target_birth) {
                    assert(tick+1==begin_tick && g.text()==child && x.g.text()==parent);
                    kids.back().tag=true;
                }''')
    branch=edit(branch,'live=N-int(free.size());','''live=N-int(free.size());
            if(gate==1 && tick+1==begin_tick) {
                endpoint=pop;
                alive_at_split=live;
            }''')
    i=future.index('    for(int bit=0;')
    j=future.index('    family.verify(pop);',i)
    future=future[:i]+'''    if(variant) {
        const bool changed=pop[slot].g.flip(109);
        assert(changed && pop[slot].g.text()==parent);
    }
'''+future[j:]
    i=future.index('                    if(u==2 && !cue')
    j=future.index('                    gains+=',i)
    future=future[:i]+'''                    if(u==4 && cue==1 && net<=0) {
                        ++visits; founder_visits+=x.founder;
                    }
'''+future[j:]
    future=edit(future,"<<visits<<' '<<gain_visits<<' '<<founder_visits<<' '<<founder_gain",
                "<<visits<<' '<<founder_visits")
    future=edit(future,'gain_visits=0, founder_gain=0, ','')
    return intro+branch+future+MAIN


def sample(index,alt):
    with TemporaryDirectory() as work:
        source=Path(work)/'birth.cpp'
        source.write_text(driver(index,alt))
        exe=base.g.BASE.build(source.parent,alt,source)
        trial=subprocess.check_output([exe,str(STARTS[index])],cwd=work)
        expected,_=base.ref(base.g.HERE/'first',base.POOL)
        check(trial==expected,'replay mismatch')
        files={}
        for name,fields in [('population',base.SLOTS),('futures',FIELDS)]:
            data=(source.parent/(name+'.txt')).read_text().replace(' ',',')
            files[f'{BIRTHS[index]}-{name}.csv']=(','.join(fields)+'\n'+data).encode()
        return files


def run(folder):
    folder.mkdir()
    with ThreadPoolExecutor(max_workers=4) as ex:
        jobs=[[ex.submit(sample,i,alt) for alt in (False,True)] for i in range(2)]
        for pair in jobs:
            a,b=(task.result() for task in pair)
            check(a==b,'compiler paths differ')
            for name,data in a.items():
                (folder/name).write_bytes(data)
                print(name,len(data),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',type=Path)
    run(a.parse_args().folder)
