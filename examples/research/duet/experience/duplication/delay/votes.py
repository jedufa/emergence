"""Replay the selected pilot under the four registered direct vote masks."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.delay import trace
a,build,run=trace.a,trace.build,trace.run
HEADER=('field','mask','entry_holders','end_holders',*a.MEASURES,'sha256')


def customize(cu,level,directory,alternate):
    trace.customize(cu,level,directory,alternate)
    src=directory.parent/'duplication/delay/study.cpp'
    def patch(old,new):
        src.write_text(build.opening.replace(src,src.read_text(),old,new))
    patch('#include "capture.hpp"','#include "capture.hpp"\n#include "votes.hpp"')
    patch('    Flow flow{};','''    Flow flow{};
    int mask_votes=-1;
    unsigned group[kCapacity]{};''')
    patch('        child.install(g,z.net[j],arm==2);','''        child.install(g,z.net[j],arm==2);
        if (mask_votes>=0) group[j]=difference(z.net[j]);''')
    patch('            net.scores(values,z.env.gain,dest);','''            if (mask_votes>=0)
                for (int i=0;i<net.size();++i) {
                    const bool special=(group[j]>>i)&1u;
                    if (!(mask_votes & (special ? 1 : 2))) values[i]=net.h[i];
                }
            net.scores(values,z.env.gain,dest);''')
    patch('#include "tests.hpp"','#include "tests.hpp"\n#include "branches.hpp"')
    patch('    snapshot(*z,path+".entry");','''    snapshot(*z,path+".entry");
    branches(*z,w,seed,novel);''')


def obtain(row,folder,mode):
    with tempfile.TemporaryDirectory() as tmp:
        exe=build.opening.build(Path(tmp),mode,HERE/'study.cpp',customize=customize)
        dest=Path(tmp)/'decisions.jsonl'
        base=Path(tmp)/'fork'
        os.environ['DUET_CHOICE_RECORD']=str(dest)
        os.environ['DUET_VOTES']=str(base)
        observed=run.execute(exe,tuple(row[k] for k in a.IDS),folder)
        a.check(observed==row,'original replay drift')
        import json
        records=[json.loads(line) for line in dest.read_text().splitlines()]
        a.check(records==json.loads((folder/'energy-decisions.json').read_text())['records'],
                'decision capture drift')
        text=StringIO(newline='')
        out=csv.writer(text,lineterminator='\n')
        out.writerow(HEADER)
        with base.with_suffix('.csv').open(newline='') as f:
            for values in csv.reader(f):
                data=Path(f'{base}.{values[0]}.{values[1]}').read_bytes()
                out.writerow([*values,sha256(data).hexdigest()])
        run.save(folder/('votes-'+mode+'.csv'),text.getvalue().encode('ascii'))


def verify_mode(row,folder,mode):
    with (folder/('votes-'+mode+'.csv')).open(newline='') as f:
        reader=csv.DictReader(f)
        a.check(tuple(reader.fieldnames)==HEADER,'vote schema')
        records=list(reader)
    a.check([(int(r['field']),int(r['mask'])) for r in records]==
            [(f,m) for f in (row['seed'],row['field']) for m in range(4)],'vote arms')
    for r in records:
        original=int(r['field'])==row['seed']
        a.check(r['entry_holders']==records[0]['entry_holders'] and
                0<=int(r['entry_holders'])<=row['active'] and
                0<=int(r['end_holders'])<=int(r['active'])<=512,'vote census')
        a.check(0<int(r['ticks'])<=14400 and (not int(r['active']) or int(r['ticks'])==14400)
                and 0<=int(r['altered'])<=int(r['decisions']),'vote horizon')
        ref=None
        if r['mask']=='0':
            ref='normal' if original else 'novel'
        elif original and r['mask']=='3':
            ref='cut'
        if ref:
            a.check(all(str(row[ref+'_'+k])==r[k] for k in (*a.MEASURES,'sha256')),
                    'mask control drift')
    return records


def verify(folder,mode=None):
    rows=a.read(folder/('main.csv' if (folder/'main.csv').exists() else 'pilot.csv'))
    row,=[r for r in rows if r['seed']==1647111814 and r['sensor']=='energy'
          and r['period']==3 and r['arm']=='delay']
    if mode:
        obtain(row,folder,mode)
        verify_mode(row,folder,mode)
        print(mode,'all parent outcomes, decision records and mask controls matched')
    else:
        a.check(verify_mode(row,folder,'main')==verify_mode(row,folder,'alt'),'vote build drift')
        print('Both vote builds and all 8 branches agree.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=HERE/'data')
    cli.add_argument('--mode',choices=('main','alt'),help='run the native replay')
    args=cli.parse_args()
    verify(args.data,args.mode)
