"""Reconstruct selected comparator births and private strand lines. One serial worker."""
import argparse
from collections import Counter
from pathlib import Path
from struct import Struct, unpack_from
import subprocess
from tempfile import TemporaryDirectory
import time

from engine.tw_rngv2.philox import philox4x32_10
from . import audit, comparator, focal, run as r
from .garden_verify import draw, fold, rotate
from .subjects_audit import decode, length, sign

FAMILIES = focal.FAMILIES
HEAD, BIRTH = Struct('<7I'), Struct('<3I52b')
PHASE = ('tick','active','nonempty','subtract','directional')
END = 57600


def inputs():
    parents,starts = {},{}
    for tag,seed in FAMILIES.items():
        data = r.HERE/'data'
        if tag=='discovery':
            source = data/'discovery/structure/structure.csv'
            phases = data/'comparator/development.csv'
        else:
            group = data/'expansion'/('g2' if tag=='b05' else 'g3')
            source = group/'worlds/results.csv'
            phases = group/'interventions/narrow-development.csv'
        x, = (v for v in audit.rows(source) if v['seed']==seed and
              v.get('arm',v.get('layout'))=='rotating_scattered')
        census = [tuple(int(v[k]) for k in PHASE) for v in audit.rows(phases)
                  if v.get('seed',seed)==seed]
        r.require([v[0] for v in census]==list(range(0,END+1,2400))
                  and census[0]==(0,256,0,0,0) and census[-1][1]==int(x['entry_active']),
                  'source census')
        parents[tag] = [r.digest(source),r.digest(phases)]
        starts[tag] = x,census
    return parents,starts


def pins():
    return dict(plan=r.digest(r.HERE/'origins.md'),native=r.digest(r.HERE/'origins.cpp'))


def collect(work):
    parents,starts = inputs()
    r.require(not work.is_relative_to(r.REPO),'private work only')
    private = work/'private'
    private.mkdir(parents=True,mode=0o700)
    receipt = dict(parents=parents,**pins())
    start = time.monotonic()
    for mode in ('main','alt'):
        with TemporaryDirectory(dir=work) as directory:
            exe = r.build(Path(directory),mode,'origins.cpp')
            listing = exe.with_suffix('.sources')
            common = [x for x in listing.read_text().splitlines() if not x.endswith('full_evolution_v2.cu')]
            if mode=='main':
                expected = common
            r.require(common and common==expected,'build source drift')
            receipt[mode] = dict(binary=r.digest(exe),sources=r.digest(listing),traces={})
            exe.rename(private/(mode+'.bin'))
            listing.rename(private/(mode+'.sources'))
            print('built',mode,round(time.monotonic()-start,1),flush=True)
    for mode in ('main','alt'):
        for tag,(x,_) in starts.items():
            dest = private/mode/tag
            dest.mkdir(parents=True)
            with (dest/'events').open('xb') as f, (dest/'errors').open('xb') as err:
                subprocess.run([private/(mode+'.bin'),dest,x['seed'],x['field']],
                               stdout=f,stderr=err,check=True)
            for name in ('prefix','entry','entry.prior'):
                r.require(r.digest(dest/name)==x[name.replace('.','_')+'_sha256'],'native frame')
            receipt[mode]['traces'][tag] = r.digest(dest/'events')
            print(mode,tag,round(time.monotonic()-start,1),flush=True)
    r.require(receipt['main']['traces']==receipt['alt']['traces'],'private replay drift')
    r.emit(private/'builds.json',receipt)


def key(seed,tick):
    # W32 epoch three, world one. Tick is the number of completed decisions.
    t = tick-1
    a = seed ^ rotate(1,13) ^ rotate(t,3) ^ 0x9e3779b9 ^ 3
    b = rotate(seed,11) ^ rotate(1,19) ^ rotate(t,9) ^ 0xbb67ae85
    a = (a+rotate(b,15)) & 0xffffffff
    b ^= rotate(a,21)
    a = (a+rotate(b,9)) & 0xffffffff
    return a,b


def strand(k,uid,side,n,b):
    # Native leading 22 sites use the legacy two-row mutation order, even
    # on shorter or longer strands. Read only the loci needed by this assay.
    order = [0,10,1,11,9,20,19,21]+[x for i in range(7) for x in (2+i,12+i)]
    out = list(b)
    for d in range(6):
        draws = philox4x32_10((uid^rotate(side,17),rotate(0x71cf03,7)^rotate(d,29),
                               0x71cf03^rotate(side,23),rotate(uid,13)^rotate(d,5)),k)
        for locus,value in zip(order[d*4:d*4+4],draws):
            if locus<length(n) and value%1024<8:
                out[locus] = min(3,max(-3,out[locus]+(1 if value&1024 else -1)))
    size,source,_,_ = draw(k,0x71d101,uid,side)
    after = min(6,n+1) if size%1024<24 else max(0,n-1) if size%1024<48 else n
    for i in range(length(after),22):
        out[i] = 0
    return after,tuple(out),(source*n)>>32


def phenotype(pair):
    return comparator.circuit([a+b for a,b in zip(pair[0][1],pair[1][1],strict=True)],
                              max(pair[0][0],pair[1][0]))


def spot(seed,tick,uid,bits,inherited,child,before,twin):
    k = key(seed,tick)
    r.require((fold(draw(k,0x71cf02,uid,0))&3)==bits,'parental draw')
    pair = [strand(k,uid,a,x[0],x[1]) for a,x in enumerate(inherited)]
    r.require(phenotype(pair)==before,'post-edit phenotype')
    src = -1
    for a,d in enumerate(inherited):
        n = d[0]
        if n and pair[a][0]==n+1 and pair[1-a][0]<=n:
            src = pair[a][2]
            if n==1:
                # A new row one copies the input and diagonal of row zero.
                b = list(pair[a][1])
                b[10] = sign(pair[0][1][0]+pair[1][1][0])
                b[21] = sign(pair[0][1][9]+pair[1][1][9])
                pair[a] = (2,tuple(b),src)
    r.require(src==twin and [x[:2] for x in pair]==child,'duplication or strand drift')


def ancestral(inherited,child,tick,uid,duplicate,carrier):
    """Trace real private copies. Preserve row origin across edits while still present."""
    result = []
    for side,(parent,(n,b)) in enumerate(zip(inherited,child,strict=True)):
        origin,exact = None,0
        if n>=2:
            origin = parent[2] if parent[0]>=2 else (tick,uid,side,duplicate==side)
            exact = parent[3] if parent[0]>=2 and b==parent[1] else 0
            if carrier and not exact:
                exact = tick
        result.append((n,b,origin,exact))
    return result


def lineages(live,roots):
    paths = [x[1] for x in live.values() if x[0]==2]
    distinct = 0
    for mask in paths:
        distinct |= mask
    surviving = [t for i,t in enumerate(roots) if distinct&(1<<i)]
    first = (1<<roots.count(roots[0]))-1
    strands = [s for kind,_,pair in live.values() if kind==2 for s in pair if s[0]>=2]
    origins = {s[2] for s in strands}
    r.require(paths and all(paths) and surviving and all(s[3] for s in strands),'entry ancestry')
    return dict(acquisitions=len(roots),entry_roots=len(surviving),
                earliest_entry_root=min(surviving),latest_entry_root=max(surviving),
                first_tick_roots_at_entry=surviving.count(roots[0]),
                first_tick_descendants=sum(bool(mask&first) for mask in paths),
                strands=len(strands),growths=len(origins),duplicate_growths=sum(x[3] for x in origins),
                duplicated_strands=sum(s[2][3] for s in strands),
                earliest_growth=min(x[0] for x in origins),latest_growth=max(x[0] for x in origins),
                earliest_identical_carrier=min(s[3] for s in strands),
                identical_since_first=sum(s[3]==roots[0] for s in strands))


TYPES = [(a,b,c) for a in range(3) for b in range(a,3) for c in range(3)]
EVENTS = ('births','transmitted_carrier','edit_gain','edit_loss','duplicate','second_row_copy','spot')
INTERVAL = ('births','carrier_births','acquisitions','losses','duplicate','second_row_copy','disappearances')
FIRST = ('first','first_tenth','first_quarter','first_half')
CROSSINGS = tuple(k+suffix for k in FIRST for suffix in ('','_alive','_carriers'))


def analyze(tag,folder,x,census):
    empty = (0,(0,)*22,None,0)
    live = {j:(0,0,[empty,empty]) for j in range(1,257)}
    roots,events,series = [],{k:Counter() for k in TYPES},[]
    totals,interval = Counter(),Counter()
    next_uid,previous,consecutive = 257,0,0
    first = dict.fromkeys(CROSSINGS,0)
    with (folder/'events').open('rb') as src:
        for tick in range(1,END+1):
            t,active,nonempty,subtract,directional,births,deaths = HEAD.unpack(src.read(HEAD.size))
            r.require(t==tick and births<=len(live)//2 and deaths<=len(live)
                      and len(live)+births-deaths==active,'birth and death totals')
            new,parents = {},set()
            for _ in range(births):
                values = BIRTH.unpack(src.read(BIRTH.size))
                uid,pa,pb,bits,ka,kb,before,after,twin,na,nb = values[:11]
                child = [(na,values[11:33]),(nb,values[33:55])]
                r.require(next_uid<=uid<next_uid+births and uid not in new and pa!=pb
                          and pa not in parents and pb not in parents and 0<=bits<4
                          and (live[pa][0],live[pb][0])==(ka,kb),'parent identity or phenotype')
                parents.update((pa,pb))
                inherited = [live[pa][2][bits&1],live[pb][2][bits>>1]]
                transmitted = phenotype(inherited)
                pre = child.copy()
                duplicate = -1
                for a,d in enumerate(inherited):
                    n,b = child[a]
                    r.require(0<=n<=6 and abs(n-d[0])<=1 and not any(b[length(n):]),'size edit')
                    if d[0] and n==d[0]+1 and child[1-a][0]<=d[0]:
                        duplicate = a
                        r.require(0<=twin<d[0],'duplication source')
                        if n==2:
                            pre[a] = (2,b[:10]+(0,)*12)
                r.require((duplicate<0)==(twin==-1) and phenotype(pre)==before and
                          phenotype(child)==after,'child kind')
                second = duplicate>=0 and child[duplicate][0]==2
                kind = min(ka,kb),max(ka,kb),after
                group = events[kind]
                carrier = after==2
                parents_with = int(ka==2)+int(kb==2)
                acquire = carrier and not parents_with
                loss = not carrier and parents_with>0
                verify = not group['births'] or uid%1024==0 or (second and not totals['second_row_copy'])
                if verify:
                    spot(int(x['seed']),tick,uid,bits,inherited,child,before,twin)
                group.update(births=1,transmitted_carrier=int(transmitted==2),
                             edit_gain=int(transmitted!=2 and before==2),
                             edit_loss=int(transmitted==2 and before!=2),
                             duplicate=int(duplicate>=0),second_row_copy=int(second),spot=int(verify))
                interval.update(births=1,carrier_births=int(carrier),acquisitions=int(acquire),
                                losses=int(loss),duplicate=int(duplicate>=0),second_row_copy=int(second))
                totals.update(duplicate_gain=int(before!=2 and carrier),
                              duplicate_loss=int(before==2 and not carrier),second_row_copy=int(second))
                mask = 0
                if acquire:
                    mask = 1<<len(roots)
                    roots.append(tick)
                    if tick==roots[0]:
                        totals.update(first_births=1,first_transmitted=int(transmitted==2),
                                      first_duplicate=int(duplicate>=0))
                elif carrier:
                    mask = live[pa][1] | live[pb][1]
                new[uid] = after,mask,ancestral(inherited,child,tick,uid,duplicate,carrier)
            next_uid += births
            for uid, in Struct('<I').iter_unpack(src.read(4*deaths)):
                r.require(uid in live and uid not in parents,'dead or reused parent')
                del live[uid]
            live.update(new)
            r.require(0<active==len(live)<=512 and directional<=subtract<=nonempty<=active
                      and directional==sum(k==2 for k,_,_ in live.values()),'live directional count')
            for k,den in zip(FIRST,(0,10,4,2)):
                if directional and not first[k] and (not den or directional*den>=active):
                    first[k],first[k+'_alive'],first[k+'_carriers'] = t,active,directional
            if directional and not previous:
                consecutive = t
            if not directional and previous:
                interval['disappearances'] += 1
            previous = directional
            if t%2400==0:
                row = (t,active,nonempty,subtract,directional)
                r.require(row==census[t//2400] and subtract==sum(k>0 for k,_,_ in live.values())
                          and nonempty==sum(bool(pair[0][0] or pair[1][0]) for _,_,pair in live.values()),
                          'original census mismatch')
                series.append(dict(cohort=tag,**dict(zip(PHASE,row)),
                                   **{k:interval[k] for k in INTERVAL}))
                interval.clear()
        r.require(not src.read(1) and next_uid-257==int(x['births'])-int(x['challenge_births']),
                  'trailing events or birth total')
    frame = (folder/'entry').read_bytes()
    roster = decode(frame)
    ids = unpack_from('<512Q',frame,32000)
    r.require({ids[j] for j in roster}==live.keys(),'terminal roster')
    pos = 265472
    for j,(b,h,_) in roster.items():
        kind,_,pair = live[ids[j]]
        for n,bases,_,_ in pair:
            width, = unpack_from('<i',frame,pos)
            pos += 4
            prefix = min(22,length(n))
            r.require(width==n and unpack_from(f'<{prefix}b',frame,pos)==bases[:prefix],
                      'terminal private strand')
            pos += length(n)
        pos += 16+4*len(h)
        age, = unpack_from('<i',frame,pos)
        pos += 4+4*min(age,6)+8*min(age,2)
        r.require(kind==comparator.circuit(b,len(h)) and len(h)==max(s[0] for s in pair) and
                  b[:22]==[sum(s[1][i] for s in pair) for i in range(min(22,len(b)))],
                  'terminal chromosome expression')
    r.require(pos==len(frame),'terminal strand coverage')
    history = dict(first,continuous=consecutive,**totals,**lineages(live,roots))
    table = [dict(cohort=tag,lower=a,upper=b,child=c,**{k:events[a,b,c][k] for k in EVENTS})
             for a,b,c in TYPES]
    return history,series,table


def accept(record,parents):
    r.require(record['parents']==parents and all(record[k]==v for k,v in pins().items())
              and record['main']['traces']==record['alt']['traces']
              and set(record['main']['traces'])==set(FAMILIES)
              and record['main']['binary']!=record['alt']['binary'],'build provenance')
    for mode in ('main','alt'):
        v = record[mode]
        r.require(all(len(x)==64 and x==bytes.fromhex(x).hex()
                      for x in [v['binary'],v['sources'],*v['traces'].values()]),'build hash')


HISTORY = (*CROSSINGS,'continuous','first_births','first_transmitted','first_duplicate',
           'duplicate_gain','duplicate_loss','second_row_copy','acquisitions','entry_roots',
           'earliest_entry_root','latest_entry_root','first_tick_roots_at_entry','first_tick_descendants',
           'strands','growths','duplicate_growths','duplicated_strands','earliest_growth','latest_growth',
           'earliest_identical_carrier','identical_since_first')


def report(x,expected,timeline,classes,h):
    def total(k,where=lambda y:True):
        return sum(y[k] for y in classes if where(y))
    def count(k):
        return sum(y[k] for y in timeline)
    r.require([tuple(v[k] for k in PHASE) for v in timeline]==expected[1:] and
              [(v['lower'],v['upper'],v['child']) for v in classes]==TYPES,'census or classes')
    for v in timeline:
        r.require(min(v[k] for k in INTERVAL)>=0 and v['acquisitions']<=v['carrier_births']<=v['births']-v['losses']
                  and v['second_row_copy']<=v['duplicate']<=v['births'],'interval totals')
    for v in classes:
        n = v['births']
        r.require(min(v[k] for k in EVENTS)>=0 and v['second_row_copy']<=v['duplicate']<=n and
                  v['edit_loss']<=v['transmitted_carrier']<=n-v['edit_gain'] and
                  int(n>0)<=v['spot']<=n,'parent counts')
    r.require(total('births')==count('births')==int(x['births'])-int(x['challenge_births']) and
              total('births',lambda y:y['child']==2)==count('carrier_births')==
              total('transmitted_carrier')+total('edit_gain')-total('edit_loss')
              +h['duplicate_gain']-h['duplicate_loss'] and
              count('acquisitions')==h['acquisitions']==total('births',lambda y:y['upper']<2 and y['child']==2)
              and count('losses')==total('births',lambda y:y['upper']==2 and y['child']<2) and
              total('duplicate')==count('duplicate') and
              total('second_row_copy')==count('second_row_copy')==h['second_row_copy'],'birth ledger')
    carriers = expected[-1][-1]
    r.require(set(h)==set(HISTORY) and min(h.values())>=0 and
              0<h['first']<=h['continuous']<=h['earliest_entry_root']<=h['latest_entry_root']<=END and
              0<h['first_births']<=h['acquisitions'] and
              max(h['first_transmitted'],h['first_duplicate'])<=h['first_births'] and
              0<h['entry_roots']<=h['acquisitions'] and h['first_tick_descendants']<=carriers and
              h['first_tick_roots_at_entry']<=min(h['first_births'],h['entry_roots']) and
              bool(h['first_tick_descendants'])==bool(h['first_tick_roots_at_entry'])==
              (h['earliest_entry_root']==h['first']) and
              bool(count('disappearances'))==(h['first']<h['continuous']),'timing or pedigree')
    r.require(carriers<=h['strands']<=2*carriers and 0<h['growths']<=h['strands'] and
              h['duplicate_growths']<=min(h['growths'],h['duplicated_strands'],h['second_row_copy'])
              and h['duplicated_strands']<=h['strands'] and h['identical_since_first']<=h['strands']
              and 0<h['earliest_growth']<=h['latest_growth']<=END and
              h['first']<=h['earliest_identical_carrier']<=END and
              bool(h['identical_since_first'])==(h['earliest_identical_carrier']==h['first']),
              'chromosome ancestry')
    for k,d in [('first',0),('first_tenth',10),('first_quarter',4),('first_half',2)]:
        upper = [v['tick'] for v in timeline if v['directional'] and
                 (not d or d*v['directional']>=v['active'])]
        alive,found = h[k+'_alive'],h[k+'_carriers']
        r.require((not upper and not h[k] and not alive and not found) or
                  (h['first']<=h[k]<=min(upper,default=END) and 1<=found<=alive<=512
                   and (not d or found*d>=alive)),'first crossing')
    r.require(h['first_births']==h['first_carriers'],'first acquisition count')
    return dict(**h,entry_carriers=carriers,births=count('births'),carrier_births=count('carrier_births'),
                losses=count('losses'),disappearances=count('disappearances'),duplicate=count('duplicate'),
                transmitted_acquisitions=total('transmitted_carrier',lambda v:v['upper']<2 and v['child']==2),
                edit_gain=total('edit_gain'),edit_loss=total('edit_loss'),spot=total('spot'))


FILES = ('development.csv','parents.csv','ancestry.csv')


def check(folder):
    parents,starts = inputs()
    rec = r.assist.load(folder/'receipt.json')
    accept(rec,parents)
    r.require(rec['driver']==r.digest(Path(__file__)) and
              rec['tables']=={name:r.digest(folder/name) for name in FILES},'readout provenance')
    data = {}
    for file,cols,count in zip(FILES,[(*PHASE,*INTERVAL),('lower','upper','child',*EVENTS),HISTORY],
                               [24,len(TYPES),1],strict=True):
        rows = audit.rows(folder/file)
        r.require([x['cohort'] for x in rows]==[tag for tag in FAMILIES for _ in range(count)]
                  and all(list(x)==['cohort',*cols] for x in rows),'assignment coverage')
        data[file] = {tag:[{k:int(x[k]) for k in cols} for x in rows if x['cohort']==tag]
                      for tag in FAMILIES}
    return {tag:report(x,census,data[FILES[0]][tag],data[FILES[1]][tag],data[FILES[2]][tag][0])
            for tag,(x,census) in starts.items()}


def summarize(work):
    parents,starts = inputs()
    r.require(not work.is_relative_to(r.REPO),'private work only')
    private = work/'private'
    receipt = r.assist.load(private/'builds.json')
    accept(receipt,parents)
    series,classes,history = [],[],[]
    for tag,(x,census) in starts.items():
        for mode in ('main','alt'):
            folder = private/mode/tag
            r.require(r.digest(folder/'events')==receipt[mode]['traces'][tag],'private event digest')
            for name in ('prefix','entry','entry.prior'):
                r.require(r.digest(folder/name)==x[name.replace('.','_')+'_sha256'],'native frame')
        h,phases,groups = analyze(tag,private/'main'/tag,x,census)
        r.require(set(h)==set(HISTORY),'ancestry schema')
        history.append(dict(cohort=tag,**{k:h[k] for k in HISTORY}))
        series.extend(phases)
        classes.extend(groups)
        print(tag,'checked',flush=True)
    out = work/'aggregate'
    out.mkdir()
    for file,rows in zip(FILES,[series,classes,history],strict=True):
        r.table(out/file,rows)
    receipt.update(driver=r.digest(Path(__file__)),tables={name:r.digest(out/name) for name in FILES})
    r.emit(out/'receipt.json',receipt)
    r.emit(out/'summary.json',check(out))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--verify',action='store_true')
    group.add_argument('--summarize',action='store_true')
    args = cli.parse_args()
    w = args.work.resolve()
    if args.verify:
        r.require(check(w)==r.assist.load(w/'summary.json'),'summary drift')
    else:
        if not args.summarize:
            collect(w)
        summarize(w)
