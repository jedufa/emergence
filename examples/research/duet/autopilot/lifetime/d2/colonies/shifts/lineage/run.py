"""Reproduce the archived pedigree, its living decisions and the tape analysis."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile

from ..generate import HERE as SOURCE
from ..theory.rules import check
from . import ancestry, traces, utility

HERE = Path(__file__).resolve().parent
SIM = '18496b80ee3dbd561db3e6cd239ee28d1c695c4467617a86d801824b3861c629'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ledger():
    check(digest((SOURCE/'sim.cpp').read_bytes())==SIM,'source changed')
    data = (SOURCE/'ledger'/'6000000.txt').read_bytes()
    lines = b''.join(line for line in data.splitlines(keepends=True)
                     if line.startswith(b'6000001 1 1 '))
    check(len(lines.splitlines())==3, 'expected three archived cuts')
    return lines


def compile_program(work,name):
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',
                    str(HERE/f'{name}.cpp'),'-o',str(work/name)],cwd=work,check=True)


def replay(work,lines,watch=()):
    output = subprocess.check_output([work/'replay',*map(str,watch)],cwd=work)
    check(output==lines,'ledger mismatch')


def tsv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=tuple(rows[0]),quoting=csv.QUOTE_ALL,delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def analyze(work):
    lines = ledger()
    compile_program(work,'replay')
    replay(work,lines)
    draws = (work/'draws.txt').read_bytes()
    lives,snapshots = ancestry.read_lives(work,lines)
    target = snapshots[-1]['draw']
    line = ancestry.path(lives,target)
    for row in snapshots:
        common = ancestry.common(lives,row['draw'],target)
        row.update(ancestor_with_terminal=common,ancestor_tick=lives[common].born,
                   on_path=row['draw'] in line)
    records,overview = ancestry.route(lives,line)
    entries,classes = [],[]
    for k in (1,2):
        events,stats = ancestry.population(lives,k,target)
        entries.extend(events)
        classes.append(stats)
    first = classes[0]['first_entry']['id']
    entry = next(i for i in line if lives[i].level>=1)
    check(lives[first].level==lives[entry].level==2, 'expected switch entries')
    shared = ancestry.common(lives,first,entry)
    watch = sorted({first} | {i for i in line if lives[i].level==2})
    replay(work,lines,watch)
    check((work/'draws.txt').read_bytes()==draws,'draw ID drift with logging')
    exposure,logs,totals = traces.report(lives,line,first,traces.read(work))
    compile_program(work,'utility')
    effects,outcomes = utility.study(work,lives,line,first,entry,shared)
    summary = dict(source=SIM,ledger=digest(lines),pedigree=digest((work/'lives.txt').read_bytes()),
                   traces=digest((work/'observed.txt').read_bytes()),
                   tapes=digest((work/'tapes.txt').read_bytes()),
                   individuals=len(lives)-1,genomes=len({x.g for x in lives[1:]}),
                   snapshots=snapshots,classes=classes,path=overview,
                   ancestry=ancestry.terminal_family(lives,entry),
                   exposure=exposure,utility=effects)
    return {'results.json':(json.dumps(summary,indent=2)+'\n').encode(),
            'entries.tsv':tsv(entries),'path.tsv':tsv(records),
            'exposure.tsv':tsv(totals),'ticks.tsv':tsv(logs),'utility.tsv':tsv(outcomes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='replace local evidence files')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        results = analyze(Path(name))
    for name,payload in results.items():
        path = HERE/name
        if args.write:
            path.write_bytes(payload)
        else:
            check(path.read_bytes()==payload, f'{name} differs')
        print(name,len(payload),digest(payload))


if __name__=='__main__':
    main()
