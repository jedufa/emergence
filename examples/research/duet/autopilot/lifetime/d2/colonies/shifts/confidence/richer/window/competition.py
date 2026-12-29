"""Use new assignments to test the environment chosen in model.py."""
from argparse import ArgumentParser
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tempfile
from ..arena import generate as g, report as original
from . import model as m

IDS=range(49130512,49130512+256)


def source(best,alt=False):
    edit=g.g.g.old.source.n.g.edit
    text=g.driver(alt)
    text=edit(text,'noise:{0,1,2}', 'noise:{1}')
    text=edit(text,'modes(512)<(noise==0 ? 121 : 16)',f"modes(512)<{best['switch_512']}")
    text=edit(text,'int coin=other(8);','int coin=other(64);')
    return edit(text,'noise==1 && coin==0',f"noise==1 && coin<{best['errors_64']}")


def build(best,alt):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'retake.cpp'
        path.write_text(source(best,alt))
        exe=g.g.g.old.BASE.build(path.parent,alt,path)
        return subprocess.check_output([exe,str(IDS.start),str(IDS.stop)])


def run(best):
    with ThreadPoolExecutor(2) as workers:
        a,b=list(workers.map(lambda alt:build(best,alt),(False,True)))
    g.check(a==b,'different terminal ledgers')
    out=io.StringIO()
    w=csv.writer(out,lineterminator='\n')
    w.writerow(g.FIELDS)
    for line in a.decode('ascii').splitlines():
        arena,regime,rival,*values=map(int,line.split())
        g.check(regime==1 and 0<=rival<3,'wrong comparison')
        w.writerow([arena,'window',g.RIVALS[rival],*values])
    return out.getvalue()


def analyze(raw,best):
    rows=csv.DictReader(io.StringIO(raw))
    g.check(rows.fieldnames==g.FIELDS,'fields')
    data={name:[] for name in g.RIVALS}
    for i in IDS:
        for name in g.RIVALS:
            row=next(rows)
            x={k:int(v) if k not in ('regime','rival') else v for k,v in row.items()}
            g.check((x['arena'],x['regime'],x['rival'])==(i,'window',name),'coverage')
            # The validation label distinguishes paid inversions from clean conditions.
            original.validate(dict(x,regime='exposed'))
            data[name].append(x)
    g.check(next(rows,None) is None,'extra rows')
    out={}
    for name,pairs in data.items():
        cell, d=original.cell(pairs)
        score=m.r.compare(d)
        out[name]=dict(cell,sign=score,
                       passed=score['net']>0 and score['wins']>score['losses'] and score['p']<.025)
    return dict(cells=out,sha256=sha256(raw.encode()).hexdigest(),
                switch_512=best['switch_512'],errors_64=best['errors_64'])


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--replay',action='store_true')
    opt=cli.parse_args()
    best=json.loads((m.HERE/'result.json').read_text())
    path=m.HERE/'terminal.csv'
    raw=run(best) if opt.write or opt.replay else path.read_text()
    out=analyze(raw,best)
    m.r.save(path,raw,opt.write)
    m.r.save(m.HERE/'competition.json',out,opt.write)
    for name,cell in out['cells'].items():
        print(name,cell['sign'])
