"""Recount the frozen directional screen, then remove provably silent inputs.

Read ordinary private D4 campaign directories or stream their tar.zst archives.
The output contains one row per population boundary. No individual records.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import subprocess
import tarfile

from .. import audit, campaign, paired, run as r
from ..subjects_audit import decode, length, sign
from . import alternating, ledger

PHASES = alternating.PHASES
SCREENS = ('narrow','wide','masked','union')
KEY = ('block','world','phase')
FROZEN = ('alive','nonempty','narrow','wide','beyond','multiple',*(f'row{i}' for i in range(1,6)))
EXTRA = ('rows','unreachable','zero_checks','masked','both','union','masked_rows','clipped')
COLS = (*KEY,*FROZEN,*EXTRA)


def graph(b,n):
    """Only incoming lower-index edges are expressed. A diagonal feeds the same row."""
    r.require(0<=n<=6 and len(b)==length(n),'controller width')
    rows,dead = [],set()
    for j in range(n):
        pos = length(j)
        sense = sign(b[pos])
        parents = {k:sign(b[pos+9+2*k]) for k in range(j) if b[pos+9+2*k]}
        if not sense and dead.issuperset(parents):
            dead.add(j)
        rows.append((sense,sign(b[pos+9+2*j]),parents,b[pos+7]-b[pos+2]))
    return rows,dead


def targets(rows,ignore):
    """Direct sensor, then one opposite signed copy and directional gather preference."""
    sources = {}
    mask = 0
    for j,(sense,loop,parents,motor) in enumerate(rows):
        if not sense or loop:
            continue
        effective = parents.keys()-ignore
        if not effective:
            sources[j] = sense
        elif len(effective)==1 and sense*motor>0:
            k, = effective
            if sources.get(k,0)*parents[k]==-sense:
                mask |= 1<<j
    return mask


def clip(v):
    return min(1023,max(-1023,v))


def states(rows,dead,mask,h,last,history,age):
    """Newest first. Verify every saved pre-state, including unreachable self-loops."""
    r.require(len(history)==min(7,age) and last==(history[0][0] if history else 0),
              'balance history')
    after = h
    for x,*before in history:
        r.require(0<x<=32767 and len(before)==len(rows),'reading or width')
        for j,(sense,loop,parents,_) in enumerate(rows):
            v = sense*x+loop*before[j]+sum(w*before[k] for k,w in parents.items())
            r.require(after[j]==clip(v),'private recurrence')
        r.require(all(before[j]==0 for j in dead),'unreachable prior state')
        after = before
    r.require(all(h[j]==0 for j in dead),'unreachable current state')
    r.require(age>7 or not any(after),'nonzero initial state')
    previous = history[1][0] if age>=2 else 0
    for j,(sense,*_) in enumerate(rows):
        if mask & (1<<j):
            r.require(h[j]==clip(sense*(last-clip(previous))),'two-reading subtraction')
    return int(bool(mask) and (previous>1023 or abs(last-clip(previous))>1023))


def census(frame,prior,row,phase,reference):
    r.require(sha256(frame).hexdigest()==row[phase+'_sha256'] and
              sha256(prior).hexdigest()==row[phase+'_prior_sha256'],'boundary identity')
    roster = decode(frame)
    out = dict.fromkeys((*FROZEN,*EXTRA),0)
    out['alive'] = len(roster)
    pos = 0
    for slot,(b,h,last) in roster.items():
        n = len(h)
        uid,age = unpack_from('<Qi',prior,pos)
        r.require(uid==unpack_from('<Q',frame,32000+8*slot)[0] and
                  age==unpack_from('<H',frame,26816+2*slot)[0],'roster identity')
        pos += 12
        history = [unpack_from(f'<{n+1}i',prior,pos+4*i*(n+1)) for i in range(min(7,age))]
        pos += len(history)*4*(n+1)
        rows,dead = graph(b,n)
        old,union = targets(rows,set()),targets(rows,dead)
        r.require(old==ledger.targets(b,n) and old&~union==0 and old&2==union&2,'old screen drift')
        masked = union & ~old
        out['clipped'] += states(rows,dead,union,h,last,history,age)
        out['nonempty'] += bool(n)
        out['rows'] += n
        out['unreachable'] += len(dead)
        out['zero_checks'] += len(dead)*(1+len(history))
        out['narrow'] += bool(old & 2)
        out['wide'] += bool(old)
        out['beyond'] += bool(old & ~2)
        out['multiple'] += old.bit_count()>1
        for j in range(1,n):
            out[f'row{j}'] += bool(old & (1<<j))
        out['masked'] += bool(masked)
        out['both'] += bool(old and masked)
        out['union'] += bool(union)
        out['masked_rows'] += masked.bit_count()
    r.require(pos==len(prior),'trailing history')
    r.require(all(out[k]==int(reference[k]) for k in FROZEN),'frozen ledger drift')
    return out


def paths(rows):
    return {f'cases/{i:06}/native/{phase}{suffix}':(i,phase,suffix)
            for i in range(len(rows)) for phase in PHASES for suffix in ('','.prior')}


def stream_members(stream,block,wanted):
    with tarfile.open(fileobj=stream,mode='r|') as src:
        for member in src:
            path = member.name.removeprefix('./').removeprefix('blocks/'+block+'/')
            if path not in wanted:
                continue
            r.require(member.isreg() and member.size<=524288,'invalid archive member')
            with src.extractfile(member) as f:
                yield path,f.read()


def read_frames(members,block,rows,records):
    expected = paths(rows)
    pending,cells = {},{}
    for name,data in members:
        r.require(name in expected,'duplicate or unknown boundary file')
        i,phase,suffix = expected.pop(name)
        r.require(0<=len(data)<=106496 if suffix else 265472<=len(data)<=524288,'boundary size')
        pair = pending.setdefault((i,phase),{})
        pair[suffix] = data
        if len(pair)==2:
            index = 2*i+PHASES.index(phase)
            cell = census(pair[''],pair['.prior'],rows[i],phase,records[index])
            cells[index] = dict(block=block,world=str(i),phase=phase,**cell)
            del pending[i,phase]
    r.require(not expected and len(cells)==len(records)==2*len(rows),'incomplete boundaries')
    return [cells[i] for i in range(len(cells))]


def collect(root,block):
    folder,work = root/'ledgers'/block,root/'blocks'/block
    binding = alternating.inputs(folder,block)
    records = ledger.check(folder,block)
    rows = audit.rows(folder/'results.csv')
    wanted = paths(rows)
    if work.is_dir():
        members = ((path,(work/path).read_bytes()) for path in wanted)
        cells = read_frames(members,block,rows,records)
    else:
        archive = work.with_suffix('.tar.zst')
        with subprocess.Popen(['zstd','-qdc','--',archive],stdout=subprocess.PIPE) as proc:
            members = stream_members(proc.stdout,block,wanted)
            cells = read_frames(members,block,rows,records)
            while proc.stdout.read(65536):
                pass
            r.require(proc.wait()==0,'incomplete archive')
    r.require(binding==alternating.inputs(folder,block),'ledger changed')
    return binding,cells


def validate(cell,record):
    r.require(all(cell[k]==int(record[k]) for k in FROZEN),'original counts')
    x = cell
    r.require(all(type(x[k]) is int and x[k]>=0 for k in (*FROZEN,*EXTRA))
              and x['narrow']==x['row1']<=x['wide']<=x['union']<=x['nonempty']<=x['alive']<=512
              and x['both']<=min(x['wide'],x['masked'])
              and x['union']==x['wide']+x['masked']-x['both']
              and x['nonempty']<=x['rows']<=6*x['nonempty']
              and x['masked']<=x['masked_rows']<=4*x['masked'] and x['clipped']<=x['union']
              and x['unreachable']<=x['zero_checks']<=8*x['unreachable']
              and x['unreachable']+x['union']+x['masked_rows']+
              sum(x[f'row{j}'] for j in range(1,6))<=x['rows']
              and (not x['masked'] or x['unreachable']>=x['masked']),'population counts')


def read_block(cells,reference,block):
    r.require(len(cells)==len(reference)==512,'block length')
    for i,(x,ref) in enumerate(zip(cells,reference,strict=True)):
        r.require(tuple(x)==COLS and (x['block'],x['world'],x['phase'])==
                  (block,str(i//2),PHASES[i%2]) and ref['arm']==paired.ARMS[i//2%2]
                  and ref['phase']==x['phase'],'block order')
        for k in (*FROZEN,*EXTRA):
            x[k] = int(x[k])
        validate(x,ref)
    return cells


def population(cells):
    out = {k:sum(x[k] for x in cells) for k in (*FROZEN,*EXTRA)}
    out.update(assigned=len(cells),occupied=sum(bool(x['alive']) for x in cells),
               carrier_worlds={k:sum(x[k]>0 for x in cells) for k in SCREENS},
               full_worlds={k:sum(x['alive']==x[k]>0 for x in cells) for k in SCREENS},
               added_worlds=sum(x['union']>0 and not x['wide'] for x in cells),
               mixed_worlds=sum(x['wide']>0 and x['masked']>0 for x in cells))
    return out


def summarize(cells):
    r.require(cells and len(cells)%4==0,'paired worlds')
    out = dict(founders=len(cells)//4,arms={},paired={})
    for i,arm in enumerate(paired.ARMS):
        worlds = list(zip(cells[2*i::4],cells[2*i+1::4],strict=True))
        entrants = [(x,y) for x,y in worlds if x['alive']]
        out['arms'][arm] = dict(
            entry=population([x for x,_ in worlds]),normal=population([y for _,y in worlds]),
            entrants=len(entrants),early_loss=len(worlds)-len(entrants),
            changes={k:alternating.trajectory(worlds,k) for k in SCREENS},
            among_entrants={k:alternating.table(entrants,k) for k in SCREENS})
    for j,phase in enumerate(PHASES):
        pairs = list(zip(cells[j::4],cells[2+j::4],strict=True))
        out['paired'][phase] = {k:alternating.table(pairs,k) for k in SCREENS}
    return out


def identities():
    return dict(driver=r.digest(Path(__file__)),architecture=r.digest(r.HERE/'exceptional.md'),
                screening=r.digest(r.HERE/'expansion/GENERALIZE.md'))


def run(root,block,dest):
    r.require(not dest.is_relative_to(r.REPO),'external output required')
    binding,cells = collect(root,block)
    dest.mkdir(exist_ok=True,parents=True)
    file = dest/(block+'.csv')
    r.table(file,cells)
    checked = read_block(audit.rows(file),audit.rows(root/'ledgers'/block/'circuits.csv'),block)
    r.require(checked==cells,'round trip')
    r.emit(dest/(block+'.json'),dict(binding,**identities(),counts=r.digest(file)))
    print(block,len(cells),'boundaries',flush=True)


def pool(root,dest):
    r.require(not dest.is_relative_to(r.REPO),'external output required')
    cells,blocks = [],{}
    for block in campaign.BLOCKS:
        folder = root/'ledgers'/block
        file = dest/(block+'.csv')
        binding = blocks[block] = alternating.inputs(folder,block)
        r.require(r.assist.load(dest/(block+'.json'))==
                  dict(binding,**identities(),counts=r.digest(file)),'block identity')
        cells.extend(read_block(audit.rows(file),audit.rows(folder/'circuits.csv'),block))
    out = dest/'aggregate'
    out.mkdir()
    r.table(out/'populations.csv',cells)
    r.emit(out/'receipt.json',dict(**identities(),blocks=blocks,counts=r.digest(out/'populations.csv')))
    r.emit(out/'summary.json',summarize(cells))


def check(folder,panels=None):
    """Check all public inputs without requiring the raw native frames."""
    if panels is None:
        panels = r.HERE/'data/expansion'
    file = folder/'populations.csv'
    cells = audit.rows(file)
    r.require(len(cells)==512*len(campaign.BLOCKS),'panel length')
    bindings = {}
    for g in range(4):
        worlds = panels/f'g{g+1}'/'worlds'
        reference = audit.rows(worlds/'circuits.csv')
        r.require(len(reference)==2048,'group coverage')
        for k in ('results','circuits'):
            lines = (worlds/(k+'.csv')).read_bytes().splitlines(keepends=True)
            n = 256 if k=='results' else 512
            r.require(len(lines)==1+4*n,'group length')
            for i in range(4):
                first = 4*g+i
                block = campaign.BLOCKS[first]
                segment = lines[1+n*i:1+n*(i+1)]
                binding = bindings.setdefault(block,dict(block=block))
                binding[k+'_sha256'] = sha256(lines[0]+b''.join(segment)).hexdigest()
                if k=='circuits':
                    read_block(cells[512*first:512*(first+1)],reference[n*i:n*(i+1)],block)
    r.require(r.assist.load(folder/'receipt.json')==
              dict(**identities(),blocks=bindings,counts=r.digest(file)),'receipt')
    report = summarize(cells)
    r.require(r.assist.load(folder/'summary.json')==report,'summary')
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('block',choices=(*campaign.BLOCKS,'pool','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path,nargs='?')
    a = cli.parse_args()
    if a.block=='verify':
        r.require(a.out is None,'verify takes one directory')
        print(check(a.root)['founders'],'founders')
    elif a.out is None:
        cli.error('external output directory required')
    elif a.block=='pool':
        pool(a.root.resolve(),a.out.resolve())
    else:
        run(a.root.resolve(),a.block,a.out.resolve())
