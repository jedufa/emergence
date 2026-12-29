"""Mutation-frozen birth census in previously screened rapid expansion entrants."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from struct import Struct, unpack_from
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from . import audit, campaign, latent, paired, run as r, segregation
from .expansion import alternating, ledger
from .subjects_audit import decode

LATENT = r.HERE/'data/latent'
MODES = ('main','alt')
FILES = ('prefix','state1.sealed','state3.sealed')
HEAD,DEAD = Struct('<5I'),Struct('<I')
_COMPILE = """
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from examples.research.duet.d4 import build as b
b.opening.build(Path('.'),sys.argv[2],b.HERE/'realized.cpp',customize=b.population)
"""


def protocol():
    return {f:r.digest(r.HERE/f) for f in ('realized.md','realized.cpp','world.cpp','build.py')}


def build(work):
    """Use the population checkpoint bound in both disposable serial CPU builds."""
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    info = dict(protocol=protocol())
    for mode in MODES:
        subprocess.run([sys.executable,'-IBS','-c',_COMPILE,r.REPO,mode],cwd=work,check=True)
        tree = work/(mode+'-source')
        deps = subprocess.check_output(['g++','-std=c++20','-DDUET_UNITS=2','-MM',
                                        (r.HERE/'realized.cpp').relative_to(r.REPO)],cwd=tree,text=True)
        paths = {(tree/p).resolve().relative_to(tree) for p in deps.replace('\\\n',' ').split()[1:]}
        sources = work/(mode+'.sources')
        sources.write_text(''.join(f'{r.digest(tree/p)}  {p}\n' for p in sorted(paths)))
        info[mode] = dict(sources=r.digest(sources),binary=r.digest(work/mode))
    r.require(info['protocol']==protocol() and info['main']['binary']!=info['alt']['binary'],'build')
    r.emit(work/'build.json',info)


def extract(archive,dest,block,selected):
    expected = {f'cases/{i:06}/native/{f}' for i in selected for f in FILES}
    found = set()
    with subprocess.Popen(['zstd','-qdc','--',archive],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as src:
            for m in src:
                name = m.name.removeprefix('./').removeprefix('blocks/'+block+'/')
                if name not in expected:
                    continue
                r.require(name not in found and m.isreg() and
                          0<m.size<=r.durable.MAX_BYTES+4*256*72000,'native member')
                found.add(name)
                path = dest/name
                path.parent.mkdir(parents=True,exist_ok=True)
                with src.extractfile(m) as raw,path.open('xb') as f:
                    f.write(raw.read())
        while proc.stdout.read(65536):
            pass
        r.require(proc.wait()==0 and found==expected,'checkpoint archive')


def selected_rows(root,block):
    folder = root/'ledgers'/block
    binding = alternating.inputs(folder,block)
    r.require(binding==r.assist.load(LATENT/'receipt.json')['blocks'][block],'source identity')
    records = ledger.check(folder,block)
    selected = {i:x for i,x in enumerate(audit.rows(folder/'results.csv'))
                if x['arm']==paired.MOVING and int(x['entry_active']) and not int(records[2*i]['narrow'])}
    r.require(binding==alternating.inputs(folder,block),'ledger changed')
    return selected


def once(work,src,dest,key,row):
    seed = int(row['seed'])
    dest.mkdir()
    r.require(r.digest(src/'prefix')==row['prefix_sha256'],'prefix')
    for stage in (1,3):
        state = r.restore(src,seed,stage,key)
        r.require(sha256(state).hexdigest()==row[f'state{stage}_sha256'],'checkpoint')
    for mode in MODES:
        with TemporaryDirectory(dir=dest) as name:
            path = Path(name)
            with (dest/(mode+'.err')).open('xb') as err:
                trace = subprocess.check_output([work/mode,path,row['seed'],row['field']],
                                                input=state,stderr=err,timeout=600)
            r.require(trace.decode().splitlines()==[k+' '+row[k] for k in paired.COUNTS],
                      'physical ledger')
            for k in ('entry','entry.prior','normal','normal.prior','state4'):
                r.require(r.digest(path/k)==row[k.replace('.','_')+'_sha256'],'frame or state drift')
            if mode=='main':
                (path/'entry').rename(dest/'entry')
                (path/'events').rename(dest/'events')
            else:
                r.require((path/'events').read_bytes()==(dest/'events').read_bytes(),'CPU replay')
    return sha256((dest/'events').read_bytes()).digest()


def run(root,work,block,jobs):
    r.require(not root.is_relative_to(r.REPO) and not work.is_relative_to(r.REPO),'external only')
    info = r.assist.load(work/'build.json')
    r.require(info['protocol']==protocol() and all(
        r.digest(work/m)==info[m]['binary'] and r.digest(work/(m+'.sources'))==info[m]['sources']
        for m in MODES),'build identity')
    selected = selected_rows(root,block)
    model = r.assist.load(root/'ledgers'/block/'model.json')
    key = tuple(bytes.fromhex(model[k]) for k in ('sources','binary'))
    dst = work/block
    dst.mkdir()
    digest = sha256()
    with TemporaryDirectory(dir=dst) as name:
        study = root/'blocks'/block
        if not study.is_dir():
            extract(study.with_suffix('.tar.zst'),Path(name),block,selected)
            study = Path(name)

        def one(i):
            return once(work,study/f'cases/{i:06}/native',dst/str(i),key,selected[i])

        with ThreadPoolExecutor(jobs) as pool:
            for tape in pool.map(one,selected):
                digest.update(tape)
    r.emit(dst/'receipt.json',dict(block=block,build=info,worlds=len(selected),
                                    paired_tapes=digest.hexdigest()))
    print(block,len(selected),'paired replays',flush=True)


BINS = segregation.BINS
FIELDS = ('ticks','decisions','births','noncarrier_pairs','one_carrier','two_carriers',
          *BINS,'possible','choices','first_possible','entry_pairs','entry_possible','entry_acquired',
          'carriers','from_zero','from_one','from_two','same_owner','same_owner_from_zero',
          'reproducers','first','last','present','longest','runs','peak','carrier_decisions','terminal')


def population(frame,source):
    roster = decode(frame)
    ids = unpack_from('<512Q',frame,32000)
    pairs = latent.chromosomes(frame,roster)
    live = {ids[j]:(pair,(ids[j],ids[j]),False) for j,pair in zip(roster,pairs,strict=True)}
    r.require(0 not in live and len(live)==len(roster)==int(source['entry_active'])
              and all(segregation.kind(*p)!=2 for p in pairs),'entry roster')
    return live


def analyze(stream,live,source):
    """Follow transmitted strands only. Ignore native directions until checking each birth."""
    seed = int(source['seed'])
    last_id = 256+int(source['births'])-int(source['challenge_births'])
    r.require(max(live)<=last_id,'entry allocation')
    initial = set(live)
    x = dict.fromkeys(FIELDS,0)
    reproduced = set()
    count = run_length = 0
    for t in range(1,int(source['challenge_ticks'])+1):
        tick,n,current,births,deaths = HEAD.unpack(stream.read(HEAD.size))
        r.require(tick==t and 0<len(live)<=512 and n==len(live)+births-deaths,'population balance')
        x['ticks'] += 1
        x['decisions'] += len(live)
        x['carrier_decisions'] += count
        used,newborns = set(),{}
        for _ in range(births):
            child,a,b,draw,acquired = HEAD.unpack(stream.read(HEAD.size))
            last_id += 1
            r.require(a!=b and a in live and b in live and a not in used and b not in used
                      and child==last_id and draw==segregation.bits(seed,57600+t,child),'transmission')
            used.update((a,b))
            left,u,ca = live[a]
            right,v,cb = live[b]
            i,j = draw&1,draw>>1
            strands,owners = (left[i],right[j]),(u[i],v[j])
            hit = segregation.kind(*strands)==2
            r.require(hit==acquired,'expressed carrier')
            newborns[child] = (strands,owners,hit)
            same = hit and owners[0]==owners[1]
            r.require(not same or strands[0]==strands[1],'same-owner combination')
            x['births'] += 1
            x[('noncarrier_pairs','one_carrier','two_carriers')[ca+cb]] += 1
            x['carriers'] += hit
            x[('from_zero','from_one','from_two')[ca+cb]] += hit
            x['same_owner'] += same
            count += hit
            if ca or cb:
                reproduced.update(uid for uid,k in ((a,ca),(b,cb)) if k)
            else:
                options = sum(segregation.choices(left,right))
                x[BINS[options]] += 1
                x['possible'] += options>0
                x['choices'] += options
                x['same_owner_from_zero'] += same
                if options and not x['first_possible']:
                    x['first_possible'] = t
                if a in initial and b in initial:
                    x['entry_pairs'] += 1
                    x['entry_possible'] += options>0
                    x['entry_acquired'] += hit
        for uid, in DEAD.iter_unpack(stream.read(DEAD.size*deaths)):
            r.require(uid in live,'death')
            count -= live.pop(uid)[2]
        live.update(newborns)
        r.require(n==len(live)<=512 and count==current,'post-tick census')
        if count:
            if not x['first']:
                x['first'] = t
            x['runs'] += not run_length
            run_length += 1
            x['longest'] = max(x['longest'],run_length)
            x['last'] = t
            x['present'] += 1
            x['peak'] = max(x['peak'],count)
        else:
            run_length = 0
    x.update(terminal=count,reproducers=len(reproduced))
    r.require(not stream.read(1) and len(live)==int(source['active']) and
              x['births']==int(source['challenge_births']),'complete tape')
    return x


def panel():
    """Recover the entire eligible cohort from the published expansion tables."""
    prior = latent.check(LATENT)['arms'][paired.MOVING]
    entries = audit.rows(LATENT/'populations.csv')
    cases = []
    for group in range(4):
        folder = r.HERE/f'data/expansion/g{group+1}/worlds'
        finals = audit.rows(folder/'circuits.csv')[1::2]
        for j,row in enumerate(audit.rows(folder/'results.csv')):
            entry = entries[1024*group+j]
            if j%2 and int(entry['tested']):
                r.require(row['arm']==paired.MOVING and row['entry_active']==entry['alive'],'arm')
                cases.append((entry,row,int(finals[j]['narrow'])))
    r.require(len(cases)==prior['tested'],'panel')
    return prior,cases


def validate(x,entry,row,terminal):
    t,p = x['ticks'],x['present']
    n = x['carriers']
    r.require(min(x.values())>=0 and 0<t==int(row['challenge_ticks'])<=14400 and
              int(row['entry_active'])+t-1<=x['decisions']<=min(512*t,int(row['decisions'])) and
              x['births']==int(row['challenge_births'])<=x['decisions']//2 and
              x['terminal']==terminal<=int(row['active']),'physical ledger')
    r.require(x['noncarrier_pairs']+x['one_carrier']+x['two_carriers']==x['births'] and
              x['noncarrier_pairs']==sum(x[k] for k in BINS)==x['possible']+x[BINS[0]] and
              x['choices']==sum(i*x[k] for i,k in enumerate(BINS)) and
              x['from_zero']<=x['possible'] and x['from_one']<=x['one_carrier'] and
              x['from_two']<=x['two_carriers'] and
              n==x['from_zero']+x['from_one']+x['from_two'] and
              x['entry_acquired']<=x['entry_possible']<=min(x['entry_pairs'],x['possible']) and
              x['entry_pairs']<=x['noncarrier_pairs'] and
              x['entry_acquired']+x['same_owner_from_zero']<=x['from_zero'] and
              x['same_owner_from_zero']<=x['same_owner']<=n and
              (int(entry['single']) or not x['same_owner']) and
              (int(entry['successes']) or (not x['entry_possible'] and x['same_owner']==n)),
              'transmission counts')
    r.require(bool(x['possible'])==bool(x['first_possible']) and x['first_possible']<=t and
              x['reproducers']<=min(n,x['one_carrier']+2*x['two_carriers']) and
              bool(x['reproducers'])==bool(x['one_carrier']+x['two_carriers']) and
              bool(terminal)==(x['last']==t) and terminal<=x['peak']<=min(n,512) and
              p<=x['carrier_decisions']+terminal<=p*x['peak'] and
              ((not n and not (x['first'] or p or x['last'] or x['runs'] or x['longest'])) or
               (n and 0<x['first_possible']<=x['first']<=x['last']<=t and
                0<x['runs']<=x['from_zero'] and 0<x['longest']<=p<=x['runs']*x['longest']
                and p+x['runs']-1<=x['last']-x['first']+1)),'presence')


def summary(rows):
    worlds = ('births','possible','entry_possible','entry_acquired','carriers','from_zero',
              'from_one','from_two','same_owner','reproducers','terminal')
    extent = ('last','peak','longest','present')
    totals = {k:sum(x[k] for x in rows) for k in FIELDS if k not in
              ('first_possible','first','last','peak','longest')}
    return dict(worlds=len(rows),with_any={k:sum(x[k]>0 for x in rows) for k in worlds},
                maxima={k:max((x[k] for x in rows),default=0) for k in extent},
                earliest=min((x['first'] for x in rows if x['first']),default=0),totals=totals)


def summarize(rows,prior):
    return dict(assigned=prior['empty']+prior['entrants'],early_losses=prior['empty'],
                entrants=prior['entrants'],already_present=prior['carrier'],tested=summary(rows),
                **{k:summary([x for x in rows if x['status']==k]) for k in ('latent','absent')})


def sources():
    return {f:r.digest(r.HERE/f) for f in ('realized.py','latent.py','segregation.py',
                                           'subjects_audit.py','data/latent/receipt.json')}


def pool(work):
    r.require(not work.is_relative_to(r.REPO),'external only')
    info = r.assist.load(work/'build.json')
    prior,cases = panel()
    rows,h = [],{b:sha256() for b in campaign.BLOCKS}
    for entry,source,terminal in cases:
        b,i = entry['block'],entry['world']
        path = work/b/i
        frame = (path/'entry').read_bytes()
        r.require(sha256(frame).hexdigest()==source['entry_sha256'],'entry')
        with (path/'events').open('rb') as f:
            h[b].update(sha256(f.read()).digest())
            f.seek(0)
            x = analyze(f,population(frame,source),source)
        validate(x,entry,source,terminal)
        rows.append(dict(block=b,world=i,status='latent' if int(entry['successes']) else 'absent',**x))
    tapes = {b:v.hexdigest() for b,v in h.items()}
    for b in campaign.BLOCKS:
        r.require(r.assist.load(work/b/'receipt.json')==
                  dict(block=b,build=info,worlds=sum(x['block']==b for x in rows),
                       paired_tapes=tapes[b]),'event ledger')
    out = work/'aggregate'
    out.mkdir()
    r.table(out/'worlds.csv',rows)
    r.emit(out/'summary.json',summarize(rows,prior))
    r.emit(out/'receipt.json',dict(build=info,sources=sources(),paired_tapes=tapes,
                                   rows=r.digest(out/'worlds.csv')))
    check(out)


def check(folder):
    record = r.assist.load(folder/'receipt.json')
    info,tapes = record['build'],record['paired_tapes']
    file = folder/'worlds.csv'
    r.require(info['protocol']==protocol() and info['main']['binary']!=info['alt']['binary']
              and record['sources']==sources() and record['rows']==r.digest(file)
              and set(tapes)==set(campaign.BLOCKS) and all(len(bytes.fromhex(d))==32
                  for d in [*tapes.values(),*(v for m in MODES for v in info[m].values())]),'provenance')
    prior,cases = panel()
    rows = audit.rows(file)
    for x,(entry,source,terminal) in zip(rows,cases,strict=True):
        status = 'latent' if int(entry['successes']) else 'absent'
        r.require(list(x)==['block','world','status',*FIELDS] and
                  (x['block'],x['world'],x['status'])==(entry['block'],entry['world'],status),'join')
        y = {k:int(x[k]) for k in FIELDS}
        validate(y,entry,source,terminal)
        x.update(y)
    report = summarize(rows,prior)
    r.require(report==r.assist.load(folder/'summary.json'),'summary')
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest='operation',required=True)
    for op in ('build','pool','verify'):
        cmd.add_parser(op).add_argument('work',type=Path)
    start = cmd.add_parser('run')
    start.add_argument('root',type=Path)
    start.add_argument('work',type=Path)
    start.add_argument('block',choices=campaign.BLOCKS)
    start.add_argument('--jobs',type=int,choices=(1,2),default=1)
    args = cli.parse_args()
    output = args.work.resolve()
    if args.operation=='build':
        build(output)
    elif args.operation=='run':
        run(args.root.resolve(),output,args.block,args.jobs)
    elif args.operation=='pool':
        pool(output)
    else:
        print(check(output)['tested']['worlds'],'entrants')
