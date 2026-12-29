"""Split common, unselected populations by the timing of the hazard."""
import argparse
from pathlib import Path
import tempfile
from ..richer import generate as rich
from ..richer.gapfork import generate as family

HERE = Path(__file__).resolve().parent
BASE = rich.g.old.BASE
edit = rich.g.old.source.n.g.edit
STARTS = (13000000, 14000000)
N = 512

# 0 = between pauses, 1 = after a pause, 2 = flat replay.
GATE = """int period=x.pause;
                    int threshold=(gate==2 || period<0) ? 16 :
                                  (gate==1 ? (period ? 80 : 0) : (period ? 0 : 20));
                    int change=modes(512)<threshold;
                    if(period<0) ++firsts;
                    else if(period) { ++delayed; late+=change; }
                    else { ++direct; early+=change; }
                    x.pause=0;"""
METRICS = "long long firsts=0, delayed=0, direct=0, late=0, early=0;"
EXPOSURE = """<<' '<<firsts<<' '<<direct<<' '<<delayed<<' '<<early<<' '<<late"""


def add_clock(source):
    # Only the environment reads this field. Ignore any incomplete
    # waiting interval inherited from the warmup or the saved fork.
    i = source.index('struct Rich {')
    j = source.index('};', i)
    return source[:j]+'    int pause=-1;\n'+source[j:]


def timed(loop):
    loop = edit(loop, '--x.gap;', '--x.gap; if(x.pause>=0) ++x.pause;')
    return edit(loop, 'int change=modes(512)<(noise==0 ? 121 : 16);', GATE)


def driver(alt=False, flat=False):
    source = add_clock(rich.driver(alt))
    i = source.index('void branch(')
    branch = timed(source[i:])
    branch = edit(branch, 'int noise,int enabled) {',
                  'int gate,int enabled) { const int noise=1; '+METRICS)
    if not flat:
        branch = edit(branch, "<<noise<<", "<<gate<<")
        branch = edit(branch, "<<select;", "<<select"+EXPOSURE+";")
    new = 'branch(id,pop,live,2,1);' if flat else (
        'for(int gate:{0,1}) branch(id,pop,live,gate,1);')
    branch = edit(branch, 'for(int noise:{0,1}) branch(id,pop,live,noise,1);', new)
    return source[:i] + branch


def run(folder, repeat=False, cross=False, jobs=3):
    if jobs not in range(1,9):
        raise ValueError('workers')
    start = STARTS[int(repeat)]
    alt = repeat ^ cross
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'timing.cpp'
        path.write_text(driver(alt))
        exe = BASE.build(path.parent,alt,path)
        BASE.chunks(exe,start,start+N,folder,jobs,width=4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--repeat',action='store_true')
    parser.add_argument('--cross',action='store_true')
    parser.add_argument('--jobs',type=int,default=3)
    run(**vars(parser.parse_args()))
