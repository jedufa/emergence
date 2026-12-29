"""Fresh replication shares the original mechanics and changes only initialization and arms."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import tempfile
from .. import generate as base

HERE=Path(__file__).resolve().parent
START=7000000
END=START+1024
CASES=[(q,a) for q in (0,1,8) for a in (1,2)]+[(1,3)]
HASH='18496b80ee3dbd561db3e6cd239ee28d1c695c4467617a86d801824b3861c629'


def edit(text,old,new):
    if text.count(old)!=1:
        raise ValueError('driver changed')
    return text.replace(old,new)


def driver():
    raw=(base.HERE/'sim.cpp').read_bytes()
    if sha256(raw).hexdigest()!=HASH:
        raise ValueError('base changed')
    src=edit(raw.decode(),'World pop;','Random other(31579900000ULL+id); World pop;')
    src=edit(src,'x={duplicate(a,b,init(4096)),2*signs(2)-1,signs(2)};', '''Word g=duplicate(a,b,init(4096));
        if (enabled>1) {
            g=a+8*b;
            g|=Word(legal[other(6)])<<6;
            g|=Word(legal[other(6)])<<9;
            g|=(other.core()&((Word(1)<<48)-1))<<12;
        }
        x={g,2*signs(2)-1,signs(2)};
#ifdef DUMP_FOUNDERS
        if (rate==1 && enabled==2) std::cout<<id<<' '<<g<<'\\n';
#endif''')
    src=edit(src,'Counts tally;','''#ifdef DUMP_FOUNDERS
    return;
#endif
    Counts tally;''')
    src=edit(src,'if (mutate(4)==0)', 'if (enabled!=3 && mutate(4)==0)')
    src=edit(src,'for (int enabled:{0,1}) simulate(id,q,enabled);',
             'for (int enabled:{1,2,3}) if (q==1 || enabled!=3) simulate(id,q,enabled);')
    return src


def run(folder,jobs,alt=False):
    if not 1<=jobs<=8:
        raise ValueError('worker count')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/'trial.cpp'
        source.write_text(driver())
        exe=base.build(Path(tmp),alt,source)
        base.chunks(exe,START,END,folder,jobs)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--early',action='store_true')
    cli.add_argument('--jobs',type=int,default=5)
    a=cli.parse_args()
    run(a.folder,a.jobs,a.early)
