"""Grow unselected paired colonies with occasional false first returns."""
import argparse
from pathlib import Path
import tempfile
from ..length import generate as source

BASE = source.n.g.base
IDS = range(9200000, 9200256)
REPEAT = range(9300000, 9300256)
HERE = Path(__file__).resolve().parent


def driver(alt=False):
    edit = source.n.g.edit
    warm, body = source.driver(alt).split('// Compiled after the four-state source.')
    body = edit(body, 'int gap=0;', 'int gap=0; bool first=false;')
    body = edit(body, 'if(!x.gap) {', 'if(!x.gap) {\n                        x.first=true;')
    body = edit(body, 'int cue=0;', 'int cue=0, paid=x.sign;')
    body = edit(body, '''int shock=other(32)<noise;
                    b.changes+=shock;
                    if(shock) x.sign=-x.sign;''', '''int coin=other(8);
                    bool shock=x.first && coin<noise;
                    x.first=false;
                    b.changes+=shock;
                    if(shock) paid=-paid;''')
    body = edit(body, '''constexpr int durations[4]={1,2,4,5};
                        x.gap=durations[length(4)];''', 'x.gap=1+length(5);')
    body = edit(body, 'x.sign==cue?', 'paid==cue?')
    body = edit(body, 'cue==x.sign?', 'cue==paid?')
    body = edit(body, 'cue==x.sign && grab', 'cue==paid && grab')
    body = edit(body, 'for(int noise:{0}) for(int enabled:{0,1}) branch(id,pop,live,noise,enabled);',
                'for(int noise:{0,1}) branch(id,pop,live,noise,1);')
    return warm + '// Compiled after the four-state source.' + body


def run(folder, jobs, alt=False, repeat=False):
    ids = REPEAT if repeat else IDS
    alt = repeat or alt
    if not 1 <= jobs <= 8:
        raise ValueError('workers')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / 'exception.cpp'
        path.write_text(driver(alt))
        exe = BASE.build(path.parent, alt, path)
        BASE.chunks(exe, ids.start, ids.stop if repeat or not alt else ids.start+16,
                    folder, jobs, width=8)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--alternate', action='store_true')
    p.add_argument('--repeat', action='store_true')
    a = p.parse_args()
    run(a.folder, a.jobs, a.alternate, a.repeat)
