"""Reproduce the 54 paired records, adding privately measured native score differences."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.filters.inheritance.coordinates import revisit as v
from examples.research.duet.experience.origin_link.trace import require


def customize(cu,level,opening,alt):
    v.customize(cu,level,opening,alt)
    h = opening.parent/'filters/inheritance/coordinates/revisit.hpp'
    anchor = "        std::cerr << '\\n';"
    h.write_text(v.p.r.build.replace(h,h.read_text(),anchor,(HERE/'probe.hpp').read_text()+anchor))


def replay(alt):
    points = v.cases(v.HERE)
    lines = []
    for field in v.p.r.FIELDS:
        selection = [q for (k,_),q in points.items() if int(k)==field]
        lines.append(f'{field} {len(selection)}')
        for q in selection:
            lines.append(' '.join(q[k] for k in ('arm','first_step','slot','uid')))
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        exe = v.p.r.build.build(tmp,'alt' if alt else 'main',source=v.HERE/'panel.cpp',customize=customize)
        run = subprocess.run([exe,tmp/'prefix',tmp/'source'],text=True,check=True,
                             input=v.p.observation_input(lines),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        require(sha256((tmp/'source').read_bytes()).hexdigest()==v.s.SOURCE,'origin')
        observed = [r[1:] for r in csv.reader(run.stderr.splitlines()) if r[0]=='witness']
    with (v.HERE/'choices.csv').open() as f:
        header,*expected = csv.reader(f)
    require(len(observed)==54 and [r[:-1] for r in observed]==expected and header==v.HEADER,'archived record')
    seen = {}
    for r in observed:
        key = tuple(r[:2])
        require(seen.setdefault(key,r[-1])==r[-1],'paired native values')
    require(len(seen)==27,'pairs')
    return ('field,comparison,native\n'+''.join(','.join((*k,values))+'\n'
                                               for k,values in seen.items())).encode()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--alt',action='store_true')
    cli.add_argument('--record',action='store_true')
    opts = cli.parse_args()
    measured = replay(opts.alt)
    path = HERE/'native.csv'
    if opts.record:
        with path.open('xb') as f:
            f.write(measured)
    require(path.read_bytes()==measured,'changed measurements')
    print('Matched all archived choices and recovered 27 common native score vectors')
