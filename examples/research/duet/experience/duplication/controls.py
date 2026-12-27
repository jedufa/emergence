"""Reproduce the alternate compiler and historical blank controls from the growth plan."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.duplication import analyze as a
from examples.research.duet.experience.upkeep.run import require

r = a.r
HEADER = ['seed','mode','row_sha256']


def keys(rows):
    selected = {(s,m) for s in (r.SEEDS[i] for i in [0,256,511]) for m in range(3)}
    for m in range(3):
        live = [b['seed'] for b in rows if b['mode']==m and b['active']]
        require(len(live)>=3,'missing alternate controls')
        selected.update((s,m) for s in live[:3])
    return sorted(selected)


def digest(row):
    return sha256(a.encode(r.HEADER,[row])).hexdigest()


def steps():
    data = r.origins.HERE/'data'
    with (data/'states.csv').open() as src:
        return {int(b['seed']):b['sha256'] for b in csv.DictReader(src) if b['phase']=='source'}


def historical(folder):
    expected = steps()
    require(len(expected)==243,'prior roster')
    for s,h in expected.items():
        raw = zlib.decompress((folder/f'{s}.source.z').read_bytes())
        require(sha256(raw).hexdigest()==h,f'historical blank {s}')
    print('243/243 prior living switch states matched')


def alternate(panel,out,exe):
    rows = list(a.read(panel))
    reference = {(b['seed'],b['mode']):list(map(str,b.values())) for b in rows}
    with out.open('x') as dst:
        write = csv.writer(dst,lineterminator='\n').writerow
        write(HEADER)
        for key in keys(rows):
            result = r.one(exe,*key)
            if key in reference:
                require(reference[key]==result,f'alternate {key}')
            write([*key,digest(result)])
            dst.flush()
            print('replayed',*key,flush=True)


def check(panel,out):
    rows = list(a.read(panel))
    a.check(rows,r.SEEDS)
    selected = set(keys(rows))
    expected = [(b['seed'],b['mode'],digest(b.values())) for b in rows
                if (b['seed'],b['mode']) in selected]
    require(a.encode(HEADER,expected)==out.read_bytes(),'alternate row mismatch')
    print(len(expected),'exact alternate records with five digests each')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--frames',type=Path)
    cli.add_argument('--panel',type=Path,default=a.DATA/'panel.csv')
    cli.add_argument('--output',type=Path,default=HERE/'alternate.csv')
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    if args.frames:
        historical(args.frames)
    if args.replay:
        with tempfile.TemporaryDirectory() as work:
            alternate(args.panel,args.output,r.build(Path(work),True))
    if args.panel.exists() and args.output.exists() and len(list(a.read(args.panel)))==3*len(r.SEEDS):
        check(args.panel,args.output)
    else:
        require(args.replay or args.frames,'missing files')
        print('Partial controls only. Repeat check with completed panel.')
