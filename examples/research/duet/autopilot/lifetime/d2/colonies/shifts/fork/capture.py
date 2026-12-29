"""Save the first strictly eligible correction in either confirmation arm."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import tempfile
from ..wild.generate import driver, edit, g
from ..wild import analyze as a
from ..census import check

HERE=Path(__file__).resolve().parent


def setup():
    src=edit(driver(),'simulate(id,1,1);','for (int arm:{1,2}) simulate(id,1,arm);')
    # The unmodified anchor observer can suppress founders only when none match.
    src=edit(src,'Observation o;', '''for (const auto& x:pop) { Watch test; assert(!test.tracks(x.g)); }
    int start=-1,slot=-1,chosen=-1,alternative=-1,first=-1;
    Observation o;''')
    src=edit(src,'if (x.energy<128) continue;', '''if(start<0 && o.acquired) {
                    assert(cue && gather && net==-10 && x.rec.stage==3);
                    start=tick;
                    slot=j;
                    chosen=x.rec.serial;
                    first=x.state;
                    for (int i=0;i<4;i++) {
                        if (x.rec.labels[i]==(x.rec.labels[first]^2)) alternative=i;
                    }
                    assert(alternative>=0 && x.rec.labels[alternative]/2==x.rec.old_mode);
                }
                if (x.energy<128) continue;''')
    return edit(src,'live=N-int(free.size());',r'''live=N-int(free.size());
            if (start==tick) {
                if (pop[slot].rec.serial!=chosen) slot=-1;
                std::cout<<"p "<<id<<' '<<enabled<<' '<<start<<' '<<chosen<<' '
                         <<slot<<' '<<first<<' '<<alternative;
                if (slot>=0) for (auto& z:pop) {
                    std::cout<<' '<<z.g<<' '<<z.sign<<' '<<z.rule
                             <<' '<<z.state<<' '<<z.energy<<' '<<z.gap;
                }
                std::cout<<'\n';
            }''')


def run(folder,jobs=2,start=g.START,stop=g.END):
    if not 1<=jobs<=8 or not g.START<=start<stop<=g.END:
        raise ValueError('worker count or range')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'capture.cpp'
        source.write_text(setup())
        exe=g.base.build(Path(work),False,source)
        g.base.chunks(exe,start,stop,folder,jobs)


def inspect(folder,start=g.START,stop=g.END,wild=None):
    raw=sha256()
    known={r['id']:r for r in wild} if wild else {}
    selected={}
    for i in range(start,stop,8):
        name=f'{i}.txt'
        chunk=(folder/name).read_bytes()
        raw.update(chunk)
        actual=chunk.splitlines(keepends=True)
        reference=(g.HERE/'ledger'/name).read_bytes().splitlines(keepends=True)
        expected=[line for line in reference if line.split(None,3)[1:3] in ([b'1',b'1'],[b'1',b'2'])]
        check([line for line in actual if line[:2] not in (b'p ',b'c ')]==expected
              and len(expected)==48,'fork capture changed history')
        for idx in range(i,i+8):
            for arm in (1,2):
                info=[line for line in actual if line[:2]==b'c ' and int(line.split()[1])==idx]
                check(len(info)==2,'missing observation')
                record=dict(zip(a.HEADER,map(int,info[arm-1].split()[1:]),strict=True))
                a.validate(record)
                if arm==1 and known:
                    check(all(known[idx][k]==v for k,v in record.items()),'observer drift')
                snapshots=[line for line in actual if line.startswith(f'p {idx} {arm} '.encode())]
                check(len(snapshots)==int(record['acquired']>0),'first correction missing')
                if not snapshots:
                    continue
                target=snapshots[0]
                header=list(map(int,target.split()[1:]))
                _,_,tick,serial,slot,first,alt,*pop=header
                check(0<=tick<65536 and serial>256 and -1<=slot<256 and
                      first!=alt and 0<=min(first,alt)<=max(first,alt)<4,'header error')
                check(len(pop)==(1536 if slot>=0 else 0),'missing world')
                if slot>=0:
                    v,sign,mode,state,energy,gap=pop[slot*6:slot*6+6]
                    check(a.audit(v)==2 and 0<energy<128 and state==first and gap in (0,1),'focal')
                    act=a.exact.rows_of(v)
                    def label(st):
                        pref=1 if act[st]==4 else -1
                        dest=a.exact.destination(v,st,0,False)
                        return pref,int(act[st]!=act[dest])
                    check(label(first)==(sign,mode) and label(alt)==(sign,1-mode),'bad swap')
                selected[idx,arm]=target[2:]
    return selected,raw.hexdigest()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    x=p.parse_args()
    run(x.folder,x.jobs)
