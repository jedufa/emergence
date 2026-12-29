"""Descriptive subtraction of the matched neutral label difference."""
import csv
from argparse import ArgumentParser
from . import establish as d
from .. import intervene as v


def summary():
    cells=[]
    with (d.HERE/'terminal.csv').open() as f:
        cells.append([(int(x['focal'])-int(x['other'])) for x in csv.DictReader(f)])
    cells.append([int(x[4])-int(x[5]) for x in
                  (s.split() for s in (d.HERE/'retake0.txt').read_text().splitlines())])
    results={}
    for values,n in zip(cells,(256,512),strict=True):
        d.check(len(values)==3*n,'scope')
        results[str(n)]={k:v.compare([x-z for x,z in zip(values[j::3],values[2::3],strict=True)])
                         for j,k in enumerate(('parent','removed'))}
    return results


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    out=summary()
    v.r.save(d.HERE/'paired.json',out,cli.parse_args().write)
    print(out)
