"""Re-fork the same populations after increasing the successful payment."""
import argparse
from pathlib import Path
import tempfile
from .. import generate as g

HERE = Path(__file__).resolve().parent


def driver(alt=False):
    edit = g.old.source.n.g.edit
    warm, source = g.driver(alt).split('void branch(')
    for before, after in (
            ('noise:{0,1,2}', 'noise:{0,1}'),
            ('16384,65536,262144,524288}', '16384,65536,262144}'),
            ('if(cut==524288)', 'if(cut==262144)'),
            ('paid==cue?8:-8','paid==cue?11:-8'),
            ('cue==paid?6:-10','cue==paid?9:-10'),
            ('initial+8*(a.takes-2*a.bad)', 'initial+11*(a.takes-a.bad)-8*a.bad')):
        source = edit(source, before, after)
    return warm+'void branch('+source


def run(folder, jobs, repeat=False, cross=False):
    alt = repeat ^ cross
    ids = g.REPEAT if repeat else g.IDS
    if not 1 <= jobs <= 8:
        raise ValueError('workers')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / 'food.cpp'
        path.write_text(driver(alt))
        exe = g.old.BASE.build(path.parent, alt, path)
        g.old.BASE.chunks(exe, ids.start, ids.stop, folder, jobs, width=8)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--repeat', action='store_true')
    p.add_argument('--cross', action='store_true')
    a = p.parse_args()
    run(a.folder, a.jobs, a.repeat, a.cross)
