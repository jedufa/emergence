"""Both native builds, fixed in-memory split continuation fixtures."""
import argparse
from hashlib import sha256
from pathlib import Path
import tempfile
import subprocess
import json
from examples.research.duet.experience.duplication.recurrence import stress
from examples.research.duet.experience.duplication.delay.run import save
HERE=Path(__file__).resolve().parent
SEEDS=(3957669562,2936007318,2937091394)
SPLITS=(1,63,127)
def run(mode):
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        exe=stress.driver.old.opening.build(Path(tmp),mode,HERE/'check.cpp',customize=stress.customize)
        for seed in SEEDS:
            frame=Path(tmp)/str(seed)
            output=subprocess.check_output([exe,frame],input=str(seed)+'\n',text=True)
            data=[list(map(int,l.split(','))) for l in output.splitlines()]
            assert len(data)==3
            whole=Path(str(frame)+'.full').read_bytes()
            prior=Path(str(frame)+'.full.prior').read_bytes()
            for row,split in zip(data,SPLITS,strict=True):
                assert row[0]==seed and row[2]==split and row[5]==row[7]+row[8]
                assert Path(str(frame)+'.split'+str(split)).read_bytes()==whole
                assert Path(str(frame)+'.split'+str(split)+'.prior').read_bytes()==prior
                rows.append(dict(zip(('seed','prefix','split','ticks','decisions','births','paid','first_births','next_births'),
                                     row,strict=True),frame_sha256=sha256(whole).hexdigest(),
                                 prior_sha256=sha256(prior).hexdigest()))
    return rows

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    a,b=run('main'),run('alt')
    if a!=b: raise ValueError('build mismatch')
    text=(json.dumps(a,indent=2,sort_keys=True)+'\n').encode()
    if args.record: save(HERE/'results.json',text)
    elif (HERE/'results.json').exists(): assert text==(HERE/'results.json').read_bytes()
    print(text.decode(),end='')
