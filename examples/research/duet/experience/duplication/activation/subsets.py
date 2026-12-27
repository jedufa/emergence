"""Measure every subset of differing rows on each multiple-row decision."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.activation import audit as v
from examples.research.duet.experience.upkeep.run import require

HEADER = ('seed mode step uid rows blank real decisions minimal_masks singletons '
          'shared_writer joint_required').split()


def patch(cu,level,opening,alt):
    require(alt,'alternate build')
    src = opening.parent/'duplication/activation/trace.cpp'
    target = '            slot=j; real=act(actual);'
    src.write_text(v.r.r.opening.replace(src,src.read_text(),target,
                                         '            #include "subsets.hpp"\n'+target))


def replay(events,records):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        exe = v.r.r.opening.build(root,'alt',source=HERE/'trace.cpp',customize=patch)
        for e in events:
            key = v.key(e)
            rows = records[key]
            if len(rows)<2:
                continue
            result = subprocess.run([exe,root/'prefix'],text=True,check=True,
                                    input='%d %d\n'%key,capture_output=True)
            head,*inside,tail = csv.reader(result.stdout.splitlines())
            require([*map(str,key),*head,*tail]==list(e.values()) and
                    [[*map(str,key),*row] for row in inside]==[list(w.values()) for w in rows],
                    f'different trace {key}')
            yield result.stderr.strip()


def cases(e,rows,choices):
    k = len(rows)
    require(len(choices)==1<<k and set(choices)<=set('0123456'),'subset choices')
    require(choices[0]==e['blank'] and choices[-1]==e['real'],'endpoints')
    for i,w in enumerate(rows):
        require(choices[1<<i]==w['add'] and choices[-1-(1<<i)]==w['restore'],'earlier swaps')
    minima = []
    for mask,a in enumerate(choices):
        if a==e['real'] and not any(mask&b==b for b in minima):
            minima.append(mask)
    require(minima,'no sufficient set')
    singles = [m.bit_length()-1 for m in minima if m.bit_count()==1]
    sources = {(rows[i]['writer'],rows[i]['written']) for i in singles}
    return [*v.key(e),e['step'],e['uid'],k,e['blank'],e['real'],choices,
            ' '.join(map(str,minima)),len(singles),int(len(sources)<len(singles)),int(not singles)]


def analyze(folder,record,live):
    events,rows = v.archive(folder)
    path = folder/'subsets.csv'
    if live:
        sequence = iter(replay(events,rows))
    else:
        sequence = (x['decisions'] for x in v.read(path,HEADER))
    results = []
    for e in events:
        subset = rows[v.key(e)]
        if len(subset)>1:
            results.append(cases(e,subset,next(sequence)))
    require(next(sequence,None) is None,'unread trace')
    payload = v.a.encode(HEADER,results)
    if record:
        require(live,'collect a replay')
        with path.open('xb') as f:
            f.write(payload)
    require(path.read_bytes()==payload,'reassembled subsets')
    print('mode, multiple singletons, same writer, joint required')
    print(Counter((a[1],a[-3]>=2,*a[-2:]) for a in results))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=v.DATA)
    cli.add_argument('--record',action='store_true')
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    analyze(args.data,args.record,args.replay)
