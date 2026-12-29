"""Replay the selected negative-feedback population on every horizontal shift."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import time

from . import audit, residual, run as r
from .subjects_audit import decode, length, sign

SOURCE = r.HERE/'data/residual'
DESIGN = r.HERE/'alternation.md'
SEED = '1140564972'
ARMS = ['intact','suppress','retain',*[f'last_{i}' for i in range(1,8)],
        'age','positive','difference','lag2','lag4','lag7']
COLS = [*residual.COLS,'exposed','rows','at7','carriers','multiple']


def counts(path):
    roster = decode(path.read_bytes())
    totals = [0,0]
    for b,h,_ in roster.values():
        hits = 0
        for k in range(len(h)):
            i = length(k)
            isolated = not any(b[i+9+2*j] for j in range(k))
            hits += (isolated and b[i+9+2*k]<0 and sign(b[i])*(b[i+7]-b[i+2])>0)
        totals[0] += hits>0
        totals[1] += hits>=2
    return [len(roster),*totals]


def inputs():
    result = residual.check(SOURCE)
    r.require(str(result['case'])==SEED,'investigator')
    start, = [x for x in residual.p.inputs()[0] if x['seed']==SEED]
    controls = {int(x['offset']):x for x in audit.rows(SOURCE/'readouts.csv')
                if x['seed']==SEED and x['trial']=='intact'}
    return start, controls


def execute(exe, work, start, lo, hi):
    dst = work/str(lo)
    dst.mkdir()
    with tempfile.TemporaryDirectory(dir=dst) as name, (dst/'stderr').open('xb') as err:
        root = Path(name)
        raw = subprocess.check_output([exe,root,SEED,start['field'],str(lo),str(hi)],stderr=err,timeout=4200)
        (dst/'raw').write_bytes(raw)
        for k in ('prefix','entry','entry.prior'):
            r.require(r.digest(root/k)==start[k.replace('.','_')+'_sha256'],'replayed development')
        lines = iter(raw.decode('ascii').splitlines())
        header = next(lines).split()
        initial = counts(root/'entry')
        r.require(header==['entry',*map(str,initial[1:])] and initial[0]==int(start['entry_active']),
                  'entry circuit count')
        rows = []
        order = [(s,c) for s in range(lo,hi) for c in range(len(ARMS))]
        for line,(s,c) in zip(lines,order,strict=True):
            offset,code,*values = map(int,line.split())
            r.require((offset,code)==(s,c),'native order')
            key = root/f'{s}-{c}'
            x = dict(zip(COLS,values,strict=True))
            r.require(counts(key)==[x['active'],x['carriers'],x['multiple']], 'terminal circuit count')
            rows.append(dict(seed=SEED,field=start['field'],offset=s,trial=ARMS[c],**x,
                             sha256=r.digest(key),prior=r.digest(key.with_suffix('.prior'))))
    return initial, rows


def check(folder):
    start,controls = inputs()
    receipt = r.assist.load(folder/'receipt.json')
    r.require(receipt['parent']==r.digest(SOURCE/'readouts.csv') and
              receipt['design']==r.digest(DESIGN) and receipt['results']==r.digest(folder/'copies.csv') and
              receipt['entry'][0]==int(start['entry_active']) and
              0<=receipt['entry'][2]<=receipt['entry'][1]<=receipt['entry'][0],'study provenance')
    layout = [(s,t) for s in range(32) for t in ARMS]
    out = {'exposed':{},'other':{}}
    baseline = {}
    for (s,t),x in zip(layout,audit.rows(folder/'copies.csv'),strict=True):
        r.require([x[k] for k in ('seed','field','offset','trial')]==
                  [SEED,start['field'],str(s),t], 'case order')
        z = {k:int(x[k]) for k in COLS}
        n,h = z['decisions'],z['ticks']
        r.require(min(z[k] for k in (*audit.COLS,'altered'))>=0 and 1<=h<=14400 and h<=n<=512*h
                  and 0<=z['multiple']<=z['carriers']<=z['active']<=512 and (h==14400 or not z['active'])
                  and z['births']*2<=n and z['altered']<=n and z['risk']<=n
                  and z['gathers']<=n and z['earned']+z['lost']<=7*z['gathers']
                  and z['paid']<=n and abs(z['meal'])<=7 and (t!='intact' or not z['altered'])
                  and 0<=z['at7']<=z['exposed']<=n and z['exposed']<=z['rows']<=6*z['exposed']
                  and (t=='retain' or z['altered']<=z['exposed'])
                  and (t!='lag7' or z['altered']<=z['at7'])
                  and (x['prior']==r.sha256(b'').hexdigest())==(not z['active']), 'counters')
        if t=='intact':
            baseline[s]=x
            if s in controls:
                r.require(all(controls[s][k]==x[k] for k in (*residual.COLS,'sha256','prior')),
                          'earlier control drift')
        if z['first']>=0:
            r.require(z['first']<min(h,int(baseline[s]['ticks'])) and 0<=z['before']<7 and
                      0<=z['after']<7 and z['before']!=z['after'] and z['altered'], 'first divergence')
        else:
            r.require(z['first']==z['before']==z['after']==-1 and not z['meal'] and
                      all(x[k]==baseline[s][k] for k in (*audit.COLS,'sha256','prior')), 'no divergence')
        dest = out['exposed' if s in controls else 'other']
        cell = dest.setdefault(t,dict(survived=[],lost=[],rescued=[],changed_action=0,altered=0,
                                      ticks=0,decisions=0,active=0,carriers=0,multiple=0))
        for k in ('altered','ticks','decisions','active','carriers','multiple'):
            cell[k]+=z[k]
        cell['changed_action']+=z['first']>=0
        if z['active']:
            cell['survived'].append(s)
            if not int(baseline[s]['active']):
                cell['rescued'].append(s)
        elif int(baseline[s]['active']):
            cell['lost'].append(s)
    return dict(seed=SEED,initial=receipt['entry'],cases=len(layout),**out)


def run(work, mode, jobs):
    start,_=inputs()
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    t0=time.monotonic()
    exe=r.build(work,mode,'alternation.cpp')
    t1=time.monotonic()
    rows=[]
    initial=None
    with ThreadPoolExecutor(jobs) as pool:
        for x,data in pool.map(lambda i:execute(exe,work,start,i,i+4),range(0,32,4)):
            initial = initial or x
            r.require(initial==x,'inconsistent entry')
            rows.extend(data)
            print(len(rows),round(time.monotonic()-t1,1),flush=True)
    r.table(work/'copies.csv',rows)
    r.emit(work/'receipt.json',dict(mode=mode,jobs=jobs,parent=r.digest(SOURCE/'readouts.csv'),
           design=r.digest(DESIGN),entry=initial,driver=r.digest(Path(__file__)),
           sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe),
           build_seconds=t1-t0,elapsed=time.monotonic()-t1,results=r.digest(work/'copies.csv')))
    r.emit(work/'audit.json',check(work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('--mode',choices=('main','alt'),default='main')
    cli.add_argument('--jobs',type=int,choices=range(1,9),default=2)
    a = cli.parse_args()
    run(a.work.resolve(),a.mode,a.jobs)
