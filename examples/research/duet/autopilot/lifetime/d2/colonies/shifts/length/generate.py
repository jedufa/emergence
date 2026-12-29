"""Variable-duration gaps on the same live continuation driver."""
from pathlib import Path
from argparse import ArgumentParser
import tempfile
from ..noise import generate as n

HERE=Path(__file__).resolve().parent
START=9000000
END=START+512
CUTS=(16384,65536,262144)
CASES=((0,0),(0,1))


def driver(alt=False):
    edit=n.g.edit
    text=n.driver(alt)
    warm,body=text.split('// Compiled after the four-state source.')
    # The first branch indication may already be pending at the instant of duplication.
    body=edit(body,'bool gap=false;', 'int gap=0;')
    body=edit(body,'int tick=0;', 'Random length(61021200000ULL+id); int tick=0;')
    body=edit(body,'x.gap=food(5)==0;', '''if(food(5)==0) {
                        constexpr int durations[4]={1,2,4,5};
                        x.gap=durations[length(4)];
                    }''')
    body=edit(body,'''x.gap=false;
                    ++a.gaps;
                    int change=modes(16)==0;
                    a.flips+=change;
                    x.rule^=change;
                    if(x.rule) x.sign=-x.sign;''', '''++a.gaps;
                    --x.gap;
                    if(!x.gap) {
                        int change=modes(16)==0;
                        a.flips+=change;
                        x.rule^=change;
                        if(x.rule) x.sign=-x.sign;
                    }''')
    body=edit(body,'for(int noise:{0,1})','for(int noise:{0})')
    body=edit(body,'for (int cut:{16384,65536,262144,524288})',
              'for (int cut:{16384,65536,262144})')
    body=edit(body,'if(cut==524288)', 'if(cut==262144)')
    return warm+'// Compiled after the four-state source.'+body


def run(folder,jobs,alt=False,start=START,end=END):
    if not 1<=jobs<=8 or not START<=start<end<=END:
        raise ValueError('range')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/'variable.cpp'
        source.write_text(driver(alt))
        exe=n.g.base.build(Path(tmp),alt,source)
        n.g.base.chunks(exe,start,end,folder,jobs,width=8)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--early',action='store_true')
    cli.add_argument('--jobs',type=int,default=5)
    cli.add_argument('--start',type=int,default=START)
    cli.add_argument('--end',type=int,default=END)
    a=cli.parse_args()
    run(a.folder,a.jobs,a.early,a.start,a.end)
