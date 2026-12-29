"""A held-out test of the selected two-row population. No individual output in Git."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import unpack_from
import subprocess
from tempfile import TemporaryDirectory
import time

from . import audit, isolated_loop as p, run as r
from .garden_verify import draw, fee_draw, fold
from .subjects_audit import decode, sign

SEED, FIELD = p.SEED, p.FIELD
RATES = (4,32)
MAPS = range(12)
LAGS = ('flatten','reflect')
WINDOWS = dict(two=2,three=3,four=4,six=6,zero=0)
MODES = ('intact',*LAGS,*WINDOWS,'parity')
COLS = p.COLS+['shadow_clips','path_clips']
METRICS = COLS[4:]
FACTORS = dict(start=6,fixture=6,donor=8)
CONTRASTS = ('alive4','energy4','alive32','energy32','alive_difference','energy_difference')
PRIMARY = (0,1,4,5)


def rank(label,value):
    return int(sha256(f'd4/held-loop/v1/{label}/{SEED}/{value}'.encode()).hexdigest(),16)


def phase(m):
    return 1+rank('phase',m)%255


def fixtures(path):
    frame,old,excluded,_ = p.fixtures(path,p.parent_row())
    ids = unpack_from('<512Q',frame,32000)
    slots = {ids[j]:j for j in decode(frame)}
    def choose(label,values,used,n):
        return sorted(set(values)-set(used),key=lambda v:(rank(label,v),v))[:n]
    sites = choose('site',range(1024),old,6)
    donors = [(slots[u],u) for u in choose('donor',slots,[u for j,u in excluded],8)]
    payload = ' '.join(map(str,[*map(phase,MAPS),*sites]))+'\n'+''.join(f'{j} {u}\n' for j,u in donors)
    return frame,sites,donors,payload.encode()


def hazards(m):
    def order(n,domain):
        v = list(range(n))
        for i in range(n-1,0,-1):
            attempt = 0
            while True:
                x = fold(draw((FIELD,1),domain,i,attempt))
                if x >= 2**32 % (i+1):
                    break
                attempt += 1
            j = x % (i+1)
            v[i],v[j] = v[j],v[i]
        return v
    sites, ring = order(1024,0xd4000030+m), order(256,0xd4000004)
    bad = [int(fold(draw((FIELD,1),0xd4000001,p,0)) % 1024 < 384) for p in ring]
    indices = [ring.index(16*(s//64)+(s%32)//2)+7200+phase(m) for s in sites]
    return [bytes(bad[(p+i)%256] for p in indices) for i in range(49)]


def reading(mode,energy,state):
    """Return sign of the private state, input change flag, clipping flag."""
    if mode=='intact':
        return sign(state[-1]),False,False
    if mode=='parity':
        return len(energy)%2,False,False
    if mode in WINDOWS:
        v = 0
        for e in energy[max(0,len(energy)-WINDOWS[mode]):]:
            v = p.update(v,e)
        return sign(v),False,False
    if len(energy)<7:
        return sign(state[-1]),False,False
    x = energy[-6] if mode=='flatten' else 2*energy[-7]-energy[-6]
    v = p.update(state[-8],max(1,x))
    for e in energy[-6:]:
        v = p.update(v,e)
    return sign(v),max(1,x)!=energy[-7],x<1


def trial(lines,mode,site,risk,fees,bite_size,cost,terrain,motor,ref,probes):
    x, path, energy, state = Counter(), [], [], [0]
    hp, balance = 100, 30
    for t in range(192):
        step = tuple(map(int,next(lines).split()))
        src,stock,bad,fee,a,bite,extra,e,health,live,altered = step[:11]
        base,shadow = step[11:18],step[18:]
        r.require(src==site and 0<=a<=6 and 0<=stock<=159 and fee==fees[t]
                  and bad==risk[t][site] and len(base)==7, 'fixture')
        row,col = divmod(site,32)
        site = ((row+(0,-1,0,1,0,0,0)[a])%32)*32+(col+(0,0,1,0,-1,0,0)[a])%32
        move = 1<=a<=4
        r.require(extra==(cost+terrain[site] if move else 0)
                  and bite==((1-2*bad)*min(stock,bite_size) if a==5 else 0)
                  and e==balance-fee-(a!=0)-extra+bite and health<=hp and live==(e>0 and health>0),
                  'physical ledger')
        def winner(s):
            scores = [b+s*v for b,v in zip(base,motor)]
            return scores.index(max(scores))
        factual = sign(state[-1])
        used,_,clip = reading(mode,energy,state)
        r.require(altered==(used!=factual) and winner(used)==a, 'private contribution or winner')
        if mode=='intact':
            for key,code in zip(LAGS,shadow,strict=True):
                if t<7:
                    r.require(code==-1,'premature probe')
                    continue
                q = probes[key]
                s,changed,clipped = reading(key,energy,state)
                other = winner(s)
                r.require(code==other+8*(s!=factual),'same-state shadow')
                if other!=a and not q['shadow_actions']:
                    q['first'],q['other'] = t,other
                q.update(shadow_eligible=1,shadow_input=int(changed),shadow_clips=int(clipped),
                         shadow_scores=int(s!=factual),shadow_actions=int(a!=other),
                         intact_gather=int(a==5!=other),other_gather=int(other==5!=a))
        else:
            r.require(not shadow,'unexpected probe')
            if not x['diverged']:
                r.require(t<len(ref) and ref[t][:4]==step[:4] and ref[t][10:]==base,'common state')
                if a!=ref[t][4]:
                    r.require(t and altered,'first action')
                    x.update(diverged=1,first_change_sum=t)
                else:
                    r.require(step[:10]==ref[t][:10],'common outcome')
        x.update(ticks=1,risk=bad,good=int(bite>0),bad=int(bite<0),paid=fee,altered=altered,
                 earned=max(0,bite),lost=max(0,-bite),gathers=int(a==5),attack_attempts=int(a==6),
                 moves=int(move),travel=int(move)+extra,path_clips=int(clip))
        path.append(step[:10]+base)
        energy.append(e)
        state.append(p.update(state[-1],e))
        hp,balance = health,e
        if not live:
            break
    x.update(alive=live,energy=e,health=hp,living_energy=e*live,net=e-30,gained=int(live and e>30))
    r.require(next(lines).split()==[b'end',*(str(x[k]).encode() for k in p.END)]
              and (mode=='intact' or x['diverged'] or path==ref),'native counters')
    if mode in LAGS:
        q = probes[mode]
        r.require(x['diverged']==bool(q['shadow_actions']) and (not x['diverged'] or
                  (x['first_change_sum']==q['first'] and path[q['first']][4]==q['other'])),
                  'first divergence vs intact shadow')
        x.update({k:q[k] for k in (*p.SHADOW,'shadow_clips')})
    return x,path


def aggregate(lines, frame, sites, donors):
    terrain,roster = frame[21696:22720],decode(frame)
    fees = [[int(fee_draw(SEED,i+5,t)<2) for t in range(192)] for i in range(6)]
    factors = {k:[Counter() for _ in range(n)] for k,n in FACTORS.items()}
    rows = []
    for m in MAPS:
        danger = hazards(m)
        for rate in RATES:
            risk = [danger[(t+rate*(m%4)//4)//rate] for t in range(192)]
            counts = {mode:Counter() for mode in MODES}
            for d,(j,_) in enumerate(donors):
                def trait(locus):
                    return abs(unpack_from('<h',frame,249088+2*(512*locus+j))[0])
                genome = roster[j][0]
                motor = [96*(genome[a+2]+genome[a+12]) for a in range(7)]
                for s,site in enumerate(sites):
                    fixture = (m+d+s)%6
                    expected = [b'case',*(str(v).encode() for v in (m,rate,d,s,fixture+4))]
                    r.require(next(lines).split()==expected,'assignment')
                    ref,probes = [],{k:Counter() for k in LAGS}
                    for mode in MODES:
                        x,path = trial(lines,mode,site,risk,fees[fixture],4+(trait(2)&3),
                                       1+(trait(1)&1),terrain,motor,ref,probes)
                        if mode=='intact':
                            ref,base = path,x
                        for metric,label in [('alive','alive'),('living_energy','energy')]:
                            delta = base[metric]-x[metric]
                            x['intact_'+label+'_up'] = int(delta>0)
                            x['intact_'+label+'_down'] = int(delta<0)
                            if mode=='flatten':
                                for key,index in (('start',s),('fixture',fixture),('donor',d)):
                                    factors[key][index][label+str(rate)] += delta
                        counts[mode].update(x)
            for mode,data in counts.items():
                rows.append(dict(map=m,rate=rate,mode=mode,trials=48,**{k:data[k] for k in METRICS}))
    r.require(next(lines,None) is None,'trailing records')
    return rows,factors


def contrasts(a4,e4,a32,e32):
    return dict(zip(CONTRASTS,[a4,e4,a32,e32,a4-a32,e4-e32]))


def directions(values):
    return dict(low=min(values),high=max(values),positive=sum(v>0 for v in values),
                zero=values.count(0),negative=sum(v<0 for v in values))


def sensitivity(factors):
    out = {}
    for key,groups in factors.items():
        by_group = [contrasts(*(x[k] for k in CONTRASTS[:4])) for x in groups]
        out[key] = {}
        for k in CONTRASTS:
            v = [x[k] for x in by_group]
            out[key][k] = dict(total=sum(v),within=directions(v),
                               omitted=directions([sum(v)-e for e in v]))
    return out


def rule(by_map):
    pooled = {k:sum(x[k] for x in by_map) for k in CONTRASTS}
    signs = {k:directions([x[k] for x in by_map]) for k in CONTRASTS}
    reproduced = all(pooled[k]>0 and signs[k]['positive']>=8
                     for i,k in enumerate(CONTRASTS) if i in PRIMARY)
    return dict(pooled=pooled,by_map=by_map,map_directions=signs,reproduced=reproduced)


def validate(x,ref,mode):
    a,t,n = x['alive'],x['ticks'],48
    r.require(all(v>=0 for k,v in x.items() if k not in ('energy','health','net')) and
              x['gained']<=a<=n and 192*a+n-a<=t<=192*n and max(x['paid'],x['risk'])<=t and
              x['good']+x['bad']<=x['gathers'] and x['gathers']+x['moves']+x['attack_attempts']<=t and
              x['good']<=x['earned']<=7*x['good'] and x['bad']<=x['lost']<=7*x['bad'] and
              2*x['moves']<=x['travel']<=6*x['moves'] and x['energy']-30*n==x['net']==
              x['earned']-x['lost']-x['gathers']-x['paid']-x['travel']-x['attack_attempts'] and
              x['living_energy']>=a+30*x['gained'] and x['living_energy']-x['energy']<=9*(n-a),
              'aggregate physical ledger')
    r.require(x['diverged']<=n and x['diverged']<=x['altered']<=t and
              x['diverged']<=x['first_change_sum']<=191*x['diverged'] and
              x['intact_alive_up']-x['intact_alive_down']==ref['alive']-a and
              x['intact_alive_up']<=x['intact_energy_up']<=ref['alive'] and
              x['intact_alive_down']<=x['intact_energy_down']<=a and
              x['intact_energy_up']+x['intact_energy_down']<=x['diverged'] and
              (x['diverged'] or all(x[k]==ref[k] for k in p.PHYSICAL)) and
              (mode!='intact' or not x['altered']), 'paired outcomes')
    if mode in LAGS:
        r.require(x['diverged']<=x['shadow_actions']<=x['shadow_scores']<=x['shadow_input']
                  <=x['shadow_eligible']<=ref['ticks'] and
                  x['shadow_eligible']>=ref['ticks']-7*n and
                  x['intact_gather']+x['other_gather']<=x['shadow_actions'] and
                  x['first_change_sum']>=7*x['diverged'] and
                  bool(x['diverged'])==bool(x['shadow_actions']), 'lag probes')
    else:
        r.require(not any(x[k] for k in p.SHADOW),'unexpected probes')
    r.require(x['shadow_clips']<=x['shadow_eligible'] and x['path_clips']<=t and
              (mode=='reflect' or not (x['shadow_clips'] or x['path_clips'])),'clipping')


def identities():
    return dict(design=r.digest(r.HERE/'held_loop.md'),driver=r.digest(Path(__file__)),
                native=r.digest(r.HERE/'held_loop.cpp'),previous=r.digest(Path(p.__file__)),
                parent=r.digest(r.HERE/'data/residual/readouts.csv'))


def check(folder):
    p.parent_row()
    rec = r.assist.load(folder/'receipt.json')
    results,splits = folder/'populations.csv',folder/'sensitivity.json'
    r.require(all(rec[k]==v for k,v in identities().items()) and rec['populations']==r.digest(results)
              and rec['sensitivity']==r.digest(splits) and rec['main']['tape']==rec['alt']['tape']
              and rec['main']['binary']!=rec['alt']['binary']
              and all(re.fullmatch('[a-f0-9]{64}',rec[m][k]) for m in ('main','alt')
                      for k in ('binary','sources','tape')), 'receipt')
    rows = audit.rows(results)
    r.require(len(rows)==len(MAPS)*len(RATES)*len(MODES),'coverage')
    cases = {}
    for i,row in enumerate(rows):
        m,rem = divmod(i,len(RATES)*len(MODES))
        rate,mode = RATES[rem//len(MODES)], MODES[rem%len(MODES)]
        r.require(list(row)==COLS and [row[k] for k in COLS[:4]]==[str(m),str(rate),mode,'48'],
                  'map, rate or mode')
        x = {k:int(row[k]) for k in METRICS}
        cases[m,rate,mode] = x
        validate(x,cases[m,rate,'intact'],mode)
        if mode=='reflect':
            flat = cases[m,rate,'flatten']
            r.require(x['shadow_eligible']==flat['shadow_eligible'] and
                      x['shadow_input']<=flat['shadow_input']<=x['shadow_input']+x['shadow_clips'],
                      'shadow eligibility or clipping')
    def pooled(maps):
        return {str(s):{m:{k:sum(cases[i,s,m][k] for i in maps) for k in METRICS}
                        for m in MODES} for s in RATES}
    report = rule([contrasts(*(cases[i,s,'intact'][k]-cases[i,s,'flatten'][k]
                               for s in RATES for k in ('alive','living_energy'))) for i in MAPS])
    strata = r.assist.load(splits)
    r.require(set(strata)==set(FACTORS),'factor coverage')
    for key,n in FACTORS.items():
        r.require(set(strata[key])==set(CONTRASTS),'contrast coverage')
        for k,x in strata[key].items():
            total = report['pooled'][k]
            a,b = x['within'],x['omitted']
            r.require(x['total']==total and b['low']==total-a['high'] and b['high']==total-a['low'],
                      'omission range')
            for d,scale in ((a,1),(b,n-1)):
                pos,neg,z = d['positive'],d['negative'],d['zero']
                r.require(min(pos,neg,z)>=0 and pos+neg+z==n and (d['low']<0)==bool(neg)
                          and (d['high']>0)==bool(pos) and
                          neg*d['low']+pos<=total*scale<=pos*d['high']-neg,'stratum directions')
    quarter = [pooled(range(i,12,4)) for i in range(4)]
    return dict(origins=1,donors=8,maps=12,trials_per_cell=576,trials=len(rows)*48,
                decisions=sum(x['ticks'] for x in cases.values()),primary=report,
                totals=pooled(MAPS),quarters=quarter)


def run(parent,work):
    r.require(not work.is_relative_to(r.REPO),'external directory required')
    source = parent/str(SEED)/'16-0'
    frame,sites,donors,payload = fixtures(source)
    receipt = identities()
    private = work/'private'
    private.mkdir(parents=True,mode=0o700)
    start = time.monotonic()
    for mode in ('main','alt'):
        with TemporaryDirectory(dir=work) as directory:
            exe = r.build(Path(directory),mode,'held_loop.cpp')
            listing = exe.with_suffix('.sources')
            common = [x for x in listing.read_text().splitlines() if not x.endswith('full_evolution_v2.cu')]
            if mode=='main':
                expected = common
            r.require(common and common==expected,'build source drift')
            receipt[mode] = dict(binary=r.digest(exe),sources=r.digest(listing))
            exe.rename(private/(mode+'.bin'))
            listing.rename(private/(mode+'.sources'))
            print('built',mode,round(time.monotonic()-start,1),flush=True)
    for mode in ('main','alt'):
        tape = private/mode
        with tape.open('xb') as f, (private/(mode+'.log')).open('xb') as err:
            subprocess.run([private/(mode+'.bin'),source],input=payload,stdout=f,stderr=err,check=True)
        receipt[mode]['tape'] = r.digest(tape)
        print(mode,round(time.monotonic()-start,1),flush=True)
    r.require(receipt['main']['tape']==receipt['alt']['tape'],'private replay drift')
    with (private/'main').open('rb') as f:
        rows,factors = aggregate(f,frame,sites,donors)
    out = work/'aggregate'
    out.mkdir()
    r.table(out/'populations.csv',rows)
    r.emit(out/'sensitivity.json',sensitivity(factors))
    receipt['populations'] = r.digest(out/'populations.csv')
    receipt['sensitivity'] = r.digest(out/'sensitivity.json')
    r.emit(out/'receipt.json',receipt)
    r.emit(out/'summary.json',check(out))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('work',type=Path,nargs='?')
    cli.add_argument('--verify',action='store_true')
    a = cli.parse_args()
    if a.verify:
        r.require(not a.work and check(a.source)==json.loads((a.source/'summary.json').read_text()),
                  'summary drift')
    elif a.work:
        run(a.source.resolve(),a.work.resolve())
    else:
        cli.error('work directory required')
