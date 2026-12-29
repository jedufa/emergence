"""Reconcile every census and classify the endpoint population, not just survivors."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

from . import generate as g
from .. import ledger as l
from ..richer import pauses, report as original

check = l.check
ARMS = ('between','after')
CUTS = l.CUTS[:3]
EXPOSURE = 'first direct delayed early late'.split()
STAGES = 'gradient order retained'.split()
COHORTS = ('first','repeat')


def branch(line, gate):
    words = line.split()
    check(words[2:4]==[str(gate),'1'],'treatment')
    # Both treatments use the old noisy payment decoder, which expects
    # a one in the noise field. The recorded field is now a timing gate.
    words[2]='1'
    i = len(l.archive.FIELDS)+2
    extra = dict(zip(EXPOSURE,map(int,words[i:i+5]),strict=True))
    x = l.archive.branch(' '.join(words[:i]+words[i+5:]),CUTS[-1],signed_switches=True,gain=9)
    x.update(extra)
    check(min(extra.values())>=0,'negative exposure')
    check(x['first']+x['direct']+x['delayed']==x['choices']-x['gaps'],'scheduled offers')
    check(x['first']<=x['start']+x['born'] and x['delayed']<=x['gaps'],'opportunities')
    check(x['early']<=x['direct'] and x['late']<=x['delayed'],'switches')
    check(0<=x['flips']-x['early']-x['late']<=x['first'],'first offer switches')
    check(x['early' if gate else 'late']==0,'forbidden switch')
    check(x['replaced']<=x['dropped']<=127*x['replaced'],'energy discarded')
    check(x['excess']<=9*x['died'] and x['born']<=x['takes']-x['bad'],'birth or death')
    return x


def read(folder, start, n=g.N, width=32):
    files=sorted(folder.glob('*.txt'))
    check(n%width==0 and [p.name for p in files]==[f'{i}.txt' for i in
          range(start,start+n,width)],'shard coverage')
    for pos,path in enumerate(files):
        first=start+pos*width
        with path.open(encoding='ascii') as f:
            for i in range(first,first+width):
                warm=[l.census.decode(f.readline()) for _ in l.census.CUTS]
                check([(x['id'],x['cut'],x['rate'],x['active']) for x in warm]==
                      [(i,t,1,1) for t in l.census.CUTS],'warmup order')
                l.progress(warm,['tick',*l.census.COUNTS])
                endpoints=[]
                for gate in range(2):
                    rows=[branch(f.readline(),gate) for _ in CUTS]
                    check([(x['id'],x['cut'],x['start']) for x in rows]==
                          [(i,t,warm[-1]['live']) for t in CUTS],'handoff')
                    check(len({x['initial'] for x in rows})==1,'starting energy')
                    l.progress(rows,['tick',*l.archive.FIELDS[9:-1],*EXPOSURE],True)
                    endpoints.append(rows[-1])
                check(endpoints[0]['initial']==endpoints[1]['initial'],'unequal starts')
                yield i,endpoints
            check(not f.readline(),'extra records')


def classify(code):
    t=l.archive.machine(code,True)
    if not any(original.a.gradient(t,k)==31 for k in original.a.SIGNS):
        return 0,None,None
    w=pauses.order.search(code)
    if not w:
        return 1,None,None
    path=pauses.delay(t,w['states'],w['energy'],w['sign']+1)
    return 2+int(path==['pass']*6),w,path


def digest(folder):
    h=sha256()
    for path in sorted(folder.glob('*.txt')):
        h.update(path.read_bytes())
    return h.hexdigest()


def summarize(pairs):
    n=len(pairs)
    arms={}
    for gate,arm in enumerate(ARMS):
        c=Counter()
        for pair in pairs:
            c.update(pair[gate])
        arms[arm]=dict(c)
    keys=['survived',*STAGES]
    tests={k:l.census.paired(sum(a[k]>b[k] for a,b in pairs),
                             sum(a[k]<b[k] for a,b in pairs),n) for k in keys}
    live=[(a,b) for a,b in pairs if a['survived'] and b['survived']]
    return dict(assigned=n,arms=arms,tests=tests,both_survived=len(live),
                retained_among_both=[sum(p[j]['retained'] for p in live) for j in range(2)])


def census(folder,start):
    pairs=[]
    data=io.StringIO()
    out=csv.writer(data,lineterminator='\n')
    out.writerow(['pool','arm','code','occupants','draw','level','sign','cues','strong','weak',
                  'energy','strong_state','weak_state','delays'])
    totals=['live','choices','flips','shocks','gaps','born','died','replaced','edits',*EXPOSURE]
    for i,ends in read(folder,start):
        pair=[]
        for gate,x in enumerate(ends):
            stats={k:x[k] for k in totals}
            stats['survived']=int(bool(x['live']))
            for name in STAGES:
                for suffix in ('','_occupants','_draws'):
                    stats[name+suffix]=0
            for code,count in x['hist'].items():
                level,w,path=classify(code)
                if not level:
                    continue
                chosen=int(code==x['draw'])
                for name in STAGES[:level]:
                    stats[name]=1
                    stats[name+'_occupants']+=count
                    stats[name+'_draws']+=chosen
                fields=([w['sign'],''.join('A-B'[c+1] for c in w['cues']),w['strong'],
                         w['weak'],w['energy'],*w['states'],'|'.join(path)] if w else ['']*8)
                out.writerow([i,ARMS[gate],code,count,chosen,level,*fields])
            pair.append(stats)
        pairs.append(pair)
    return pairs,data.getvalue()


def compact(folder,dest,start):
    check(not dest.exists(),'destination exists')
    check(sorted(p.name for p in folder.iterdir())==
          [f'{i}.txt' for i in range(start,start+g.N,4)],'raw files')
    dest.mkdir()
    for i in range(start,start+g.N,32):
        raw=b''.join((folder/f'{j}.txt').read_bytes() for j in range(i,i+32,4))
        (dest/f'{i}.txt').write_bytes(raw)
    check(digest(folder)==digest(dest),'packing changed bytes')


def study(write=False,first=False,root=g.HERE):
    all_pairs=[]
    out={}
    for j,key in enumerate(COHORTS[:1] if first else COHORTS):
        folder=root/key
        pairs,hits=census(folder,g.STARTS[j])
        all_pairs.extend(pairs)
        result=dict(sha256=digest(folder),**summarize(pairs))
        g.family.r.save(folder/'hits.csv',hits,write)
        g.family.r.save(folder/'summary.json',result,write)
        out[key]=result
    if not first:
        pooled=summarize(all_pairs)
        tests=[out[k]['tests']['retained'] for k in COHORTS]
        pooled['replicated']=all(x['wins']>x['losses'] for x in tests) and pooled['tests']['retained']['p']<.05
        g.family.r.save(root/'pooled.json',pooled,write)
        out['pooled']=pooled
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--first',action='store_true')
    parser.add_argument('--pack',type=Path)
    args=parser.parse_args()
    if args.pack:
        j=int(not args.first)
        compact(args.pack,g.HERE/COHORTS[j],g.STARTS[j])
    for key,v in study(args.write,args.first).items():
        print(key,v['tests']['retained'])
