"""Evolve three pools from each common population. See PLAN.md."""
import argparse
from pathlib import Path
import tempfile
from ..exceptions import generate as old

IDS = range(12000000, 12000512)
REPEAT = range(12100000, 12100512)
HERE = Path(__file__).resolve().parent


def driver(alt=False):
    edit = old.source.n.g.edit
    src = old.driver(alt)
    i = src.index('if(x.gap) {', src.index('void branch('))
    j = src.index('const auto& z=', i)
    src = src[:i] + '''if(x.gap) {
                    ++a.gaps;
                    --x.gap;
                } else {
                    int change=modes(512)<(noise==0 ? 121 : 16);
                    a.flips+=change;
                    if(change) x.sign=-x.sign;
                    paid=x.sign;
                    int coin=other(8);
                    bool shock=noise==1 && coin==0;
                    b.changes+=shock;
                    if(shock) paid=-paid;
                    cue=2*food(2)-1;
                    if(food(5)==0) x.gap=1+length(5);
                }
                ''' + src[j:]
    src = edit(src, 'noise:{0,1}', 'noise:{0,1,2}')
    src = edit(src, '16384,65536,262144}', '16384,65536,262144,524288}')
    return edit(src, 'if(cut==262144)', 'if(cut==524288)')


def run(folder, jobs, alt=False, repeat=False):
    ids = REPEAT if repeat else IDS
    alt = repeat or alt
    if not 1 <= jobs <= 8:
        raise ValueError('workers')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / 'confidence.cpp'
        path.write_text(driver(alt))
        exe = old.BASE.build(path.parent, alt, path)
        old.BASE.chunks(exe, ids.start, ids.stop if repeat or not alt else ids.start+16,
                        folder, jobs, width=8)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--alternate', action='store_true')
    p.add_argument('--repeat', action='store_true')
    a = p.parse_args()
    run(a.folder, a.jobs, a.alternate, a.repeat)
