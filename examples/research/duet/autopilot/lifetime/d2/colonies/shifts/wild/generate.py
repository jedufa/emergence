"""Regenerate the active slow arm with a passive recorder, preserving all ledger rows."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile
from ..confirmation import generate as g
from ..confirmation.generate import edit

HERE=Path(__file__).resolve().parent


def driver():
    src=g.driver()
    src=edit(src,'struct Cell {',(HERE/'observer.hpp').read_text()+'\nstruct Cell {')
    src=edit(src,'bool gap=false;', 'bool gap=false; Watch rec{};')
    src=edit(src,'Counts tally;', 'Observation o; Counts tally;')
    src=edit(src,'tally.flips+=change;', '''tally.flips+=change;
#ifdef EARLY
                    int old_sign=x.rule?-x.sign:x.sign;
#else
                    int old_sign=x.sign;
#endif
                    x.rec.blank(o,x.g,x.state,x.rule,old_sign,change);''')
    src=edit(src,'x.energy+=net;', '''x.energy+=net;
                x.rec.offer(o,x.g,x.state,x.rule,x.sign,cue,gather,x.energy,tick);''')
    src=edit(src,'++tally.died;', 'x.rec.finish(o,0);++tally.died;')
    src=edit(src,'++tally.born;', 'x.rec.divide(o,tick);++tally.born;')
    src=edit(src,'kids.push_back({g,2*signs(2)-1,signs(2)});','''kids.push_back({g,2*signs(2)-1,signs(2)});
                kids.back().rec.born(o,g,N+tally.born);''')
    src=edit(src,'pop[slot]=kid;', '''if (pop[slot].energy>0) pop[slot].rec.finish(o,1);
                pop[slot]=kid;''')
    src=edit(src,'}\n}\nint main','''}
    for (auto& x:pop) if (x.energy>0) x.rec.finish(o,2);
    o.print(id);
}
int main''')
    return edit(src,'for (int q:{0,1,8}) for (int enabled:{1,2,3}) if (q==1 || enabled!=3) simulate(id,q,enabled);',
                'simulate(id,1,1);')


def run(folder,jobs,alt=False,start=g.START,stop=g.END):
    if not 1<=jobs<=8 or not g.START<=start<stop<=g.END:
        raise ValueError('worker count or range')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/'observe.cpp'
        source.write_text(driver())
        exe=g.base.build(Path(tmp),alt,source)
        g.base.chunks(exe,start,stop,folder,jobs)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--early',action='store_true')
    a=p.parse_args()
    run(a.folder,a.jobs,a.early)
