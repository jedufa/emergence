"""Enumerate counterfactual private strand pairs at expansion entry. No world advances."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from struct import unpack_from
import subprocess

from . import audit, campaign, comparator, paired, run as r
from .expansion import alternating, ledger, reachable
from .subjects_audit import decode, length

BINS = ('zero','one','two','three','four')
STATUS = ('empty','carrier','latent','absent')
METRICS = ('alive','narrow','tested','pairs',*BINS,'successes','participants','single','brute_pairs')
COLS = ('block','world',*METRICS)


def chromosomes(frame,roster):
    """Retain the first two private rows, padding absent loci with zeros."""
    pos,paired_strands = 265472,[]
    for b,h,_ in roster.values():
        pair = []
        for _ in range(2):
            width, = unpack_from('<i',frame,pos)
            count = min(22,length(width))
            pair.append(unpack_from(f'<{count}b',frame,pos+4)+(0,)*(22-count))
            pos += 4+length(width)
        pos += 16+4*len(h)
        age, = unpack_from('<i',frame,pos)
        pos += 4+4*min(age,6)+8*min(age,2)
        r.require(tuple(x+y for x,y in zip(*pair))==tuple(b[:22])+(0,)*max(0,22-len(b)),
                  'strand expression')
        paired_strands.append(tuple(pair))
    r.require(pos==len(frame),'frame coverage')
    return paired_strands


def features(b):
    return b[0],b[9],b[10],b[19],b[21],b[17]-b[12]


def directional(a,b):
    return (a[1]+b[1]==a[4]+b[4]==0 and
            (a[0]+b[0])*(a[2]+b[2])*(a[3]+b[3])<0 and
            (a[2]+b[2])*(a[5]+b[5])>0)


def group(pairs):
    """Equal chromosome pairs share all four outcomes, including identical draws."""
    groups = Counter(tuple(sorted(map(features,p))) for p in pairs)
    single = sum(n*sum(directional(b,(0,)*6) for b in pair) for pair,n in groups.items())
    participants,bins = set(),[0]*5
    for a,b in combinations_with_replacement(groups,2):
        n = groups[a]*(groups[a]-1)//2 if a==b else groups[a]*groups[b]
        if n:
            wins = sum(directional(x,y) for x in a for y in b)
            bins[wins] += n
            if wins:
                participants.update((a,b))
    return bins,sum(groups[pair] for pair in participants),single


def brute(pairs):
    """Original phenotype routine on four diploid sums, no grouping."""
    bins = [0]*5
    seen = set()
    for i,j in combinations(range(len(pairs)),2):
        wins = sum(comparator.circuit([v+w for v,w in zip(x,y)],2)==2
                   for x in pairs[i] for y in pairs[j])
        bins[wins] += 1
        if wins:
            seen.update((i,j))
    return bins,len(seen)


def census(frame,digest,record,whole=False):
    r.require(sha256(frame).hexdigest()==digest,'entry digest')
    roster = decode(frame)
    pairs = chromosomes(frame,roster)
    narrow = sum(directional(*map(features,x)) for x in pairs)
    r.require(len(pairs)==int(record['alive']) and narrow==int(record['narrow'])==
              sum(comparator.circuit(b,len(h))==2 for b,h,_ in roster.values()),'native roster')
    x = dict.fromkeys(METRICS,0)
    x.update(alive=len(pairs),narrow=narrow)
    if pairs and not narrow:
        bins,n,single = group(pairs)
        sample = pairs if whole else pairs[:32]
        r.require(brute(sample)==group(sample)[:2],'exhaustive sample')
        x.update(tested=1,pairs=sum(bins),participants=n,single=single,
                 successes=sum(i*v for i,v in enumerate(bins)),
                 brute_pairs=len(sample)*(len(sample)-1)//2,**dict(zip(BINS,bins)))
    return x


def read_entries(members,block,rows,records):
    expected = {f'cases/{i:06}/native/entry':i for i in range(len(rows))}
    # Full cross-check in the first eligible world of each arm in b01.
    full = set()
    if block=='b01':
        for arm in (0,1):
            eligible = [i for i in range(arm,len(rows),2) if int(records[2*i]['alive'])
                        and not int(records[2*i]['narrow'])]
            if eligible:
                full.add(eligible[0])
    out = {}
    for name,data in members:
        r.require(name in expected and 265472<=len(data)<=524288,'duplicate or invalid entry')
        i = expected.pop(name)
        cell = census(data,rows[i]['entry_sha256'],records[2*i],i in full)
        out[i] = dict(block=block,world=i,**cell)
    r.require(not expected and len(records)==2*len(rows),'missing entries')
    return [out[i] for i in range(len(rows))]


def collect(root,block,dest):
    work,folder = root/'blocks'/block,root/'ledgers'/block
    binding = alternating.inputs(folder,block)
    records = ledger.check(folder,block)
    rows = audit.rows(folder/'results.csv')
    wanted = {f'cases/{i:06}/native/entry' for i in range(len(rows))}
    if work.is_dir():
        members = ((path,(work/path).read_bytes()) for path in wanted)
        cells = read_entries(members,block,rows,records)
    else:
        archive = work.with_suffix('.tar.zst')
        with subprocess.Popen(['zstd','-qdc','--',archive],stdout=subprocess.PIPE) as proc:
            members = reachable.stream_members(proc.stdout,block,wanted)
            cells = read_entries(members,block,rows,records)
            while proc.stdout.read(65536):
                pass
            r.require(proc.wait()==0,'incomplete archive')
    r.require(binding==alternating.inputs(folder,block),'changed ledger')
    dest.mkdir(parents=True,exist_ok=True)
    file = dest/(block+'.csv')
    r.table(file,cells)
    r.emit(dest/(block+'.json'),dict(binding,driver=r.digest(Path(__file__)),rows=r.digest(file)))
    print(block,len(cells),'entries',flush=True)


def validate(x):
    n = x['alive']
    bins = [x[k] for k in BINS]
    people = x['participants']
    r.require(min(x[k] for k in METRICS)>=0 and x['narrow']<=n<=512 and
              x['tested']==int(n>0 and not x['narrow']) and
              sum(bins)==x['pairs']==x['tested']*n*(n-1)//2 and
              x['successes']==sum(i*v for i,v in enumerate(bins)) and
              people<=n and x['single']<=2*n*x['tested'] and
              x['brute_pairs'] in (x['pairs'],x['tested']*min(n,32)*(min(n,32)-1)//2),
              'exhaustive counts')
    hits = x['pairs']-x['zero']
    r.require(people<=2*hits<=people*(people-1),'distinct participants')


def status(x):
    if not x['alive']:
        return 'empty'
    if x['narrow']:
        return 'carrier'
    return 'latent' if x['successes'] else 'absent'


def summarize(cells):
    r.require(cells and len(cells)%2==0,'paired worlds')
    out = dict(founders=len(cells)//2,arms={},matched={k:dict.fromkeys(STATUS,0) for k in STATUS})
    for i,arm in enumerate(paired.ARMS):
        worlds = cells[i::2]
        total = {k:sum(x[k] for x in worlds) for k in METRICS}
        out['arms'][arm] = dict(total,**{k:sum(status(x)==k for x in worlds) for k in STATUS},
                                entrants=sum(x['alive']>0 for x in worlds),
                                tested_alive=sum(x['alive']*x['tested'] for x in worlds),
                                complementary=sum(x['successes']>0 and not x['single'] for x in worlds))
    for a,b in zip(cells[::2],cells[1::2],strict=True):
        out['matched'][status(a)][status(b)] += 1
    return out


def table(rows,reference):
    r.require(len(rows)==len(reference)==4096,'coverage')
    for i,(x,ref) in enumerate(zip(rows,reference,strict=True)):
        r.require(list(x)==list(COLS) and x['block']==campaign.BLOCKS[i//256] and
                  x['world']==str(i%256) and x['alive']==ref['alive'] and
                  x['narrow']==ref['narrow'],'entry join')
        for k in METRICS:
            x[k] = int(x[k])
        validate(x)
    return summarize(rows)


def pool(root,dest):
    cells,reference,blocks = [],[],{}
    for block in campaign.BLOCKS:
        folder = root/'ledgers'/block
        file = dest/(block+'.csv')
        binding = blocks[block] = alternating.inputs(folder,block)
        r.require(r.assist.load(dest/(block+'.json'))==
                  dict(binding,driver=r.digest(Path(__file__)),rows=r.digest(file)),'block identity')
        cells.extend(audit.rows(file))
        reference.extend(audit.rows(folder/'circuits.csv')[::2])
    report = table(cells,reference)
    out = dest/'aggregate'
    out.mkdir()
    r.table(out/'populations.csv',cells)
    r.emit(out/'receipt.json',dict(blocks=blocks,driver=r.digest(Path(__file__)),
                                  rows=r.digest(out/'populations.csv')))
    r.emit(out/'summary.json',report)


def check(folder,source=None):
    if source is None:
        source = r.HERE/'data/reachable'
    reachable.check(source)
    blocks = r.assist.load(source/'receipt.json')['blocks']
    file = folder/'populations.csv'
    r.require(r.assist.load(folder/'receipt.json')==
              dict(blocks=blocks,driver=r.digest(Path(__file__)),rows=r.digest(file)),'provenance')
    report = table(audit.rows(file),audit.rows(source/'populations.csv')[::2])
    r.require(report==r.assist.load(folder/'summary.json'),'summary')
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('block',choices=(*campaign.BLOCKS,'pool','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path,nargs='?')
    a = cli.parse_args()
    if a.block=='verify':
        r.require(a.out is None,'verify requires the public folder')
        print(check(a.root)['founders'],'founders')
    elif a.out is None or a.out.resolve().is_relative_to(r.REPO):
        cli.error('external output required')
    elif a.block=='pool':
        pool(a.root.resolve(),a.out.resolve())
    else:
        collect(a.root.resolve(),a.block,a.out.resolve())
