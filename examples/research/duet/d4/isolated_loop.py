"""One-worker terminal inheritance test. Keep decision tapes outside the checkout."""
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

from . import audit, residual, run as r
from .garden_verify import draw, fee_draw, fold
from .subjects_audit import decode, length, sign

SEED, FIELD = 1140564972, 1325474834
RATES = (0, 4, 8, 16, 32)
LAGS = (2, 6, 7)
DEPTH = {'zero':0, 'latest':1, 'two':2, 'three':3, 'six':6}
MODES = ('intact', *DEPTH, 'constant', 'lag2', 'lag6', 'lag7')
END = 'ticks alive earned lost gathers risk good bad paid'.split()
PHYSICAL = END + 'energy health net living_energy gained moves travel attack_attempts'.split()
SHADOW = 'shadow_eligible shadow_input shadow_scores shadow_actions intact_gather other_gather'.split()
PAIR = 'altered diverged first_change_sum intact_alive_up intact_alive_down intact_energy_up intact_energy_down'.split()
COLS = ['map','rate','mode','trials',*PHYSICAL,*PAIR,*SHADOW]


def parent_row():
    folder = r.HERE/'data/residual'
    residual.check(folder)
    row, = (x for x in audit.rows(folder/'readouts.csv')
            if x['seed']==str(SEED) and x['offset']=='16' and x['trial']=='intact')
    r.require((row['field'],row['ticks'],row['active']) == (str(FIELD),'14400','469'), 'terminal source')
    return row


def motif(b):
    return (len(b)==length(2) and not b[length(1)+9] and
            all(b[length(i)]>0 and b[length(i)+9+2*i]<0 for i in range(2)) and
            sum(b[length(i)+7]-b[length(i)+2] for i in range(2))>0)


def fixtures(path, root):
    frame = path.read_bytes()
    r.require(sha256(frame).hexdigest()==root['sha256'] and
              r.digest(path.with_suffix('.prior'))==root['prior'], 'terminal identity')
    roster, ids = decode(frame), unpack_from('<512Q',frame,32000)
    slots = {ids[j]:j for j in roster}
    r.require(len(slots)==len(roster)==469 and all(motif(b) and h[0]==h[1]
              for b,h,_ in roster.values()), 'selected population structure')
    def first(label, values, n):
        def rank(v):
            return sha256(f'd4/isolated-loop/v1/{label}/{SEED}/{v}'.encode()).digest(), v
        return sorted(values, key=rank)[:n]
    sites = first('site',range(1024),4)
    donors = [(slots[u],u) for u in first('donor',slots,16)]
    payload = ' '.join(map(str,sites))+'\n'+''.join(f'{j} {u}\n' for j,u in donors)
    return frame,sites,donors,payload.encode()


def hazards(index):
    def order(n,domain):
        p = list(range(n))
        for j in range(n,1,-1):
            attempt = 0
            while True:
                x = fold(draw((FIELD,1),domain,j-1,attempt))
                if x >= 2**32 % j:
                    break
                attempt += 1
            p[j-1],p[x % j] = p[x % j],p[j-1]
        return p
    sites, ring = order(1024,0xd4000021+index), order(256,0xd4000004)
    bad = [int(fold(draw((FIELD,1),0xd4000001,p,0)) % 1024 < 384) for p in ring]
    indices = [ring.index(16*(s//64)+(s%32)//2)+57600//8 for s in sites]
    return [bytes(bad[(p+i)%256] for p in indices) for i in range(48)]


def update(previous, value):
    return min(1023,max(-1023,value-previous))


def signal(mode, energy, state):
    t = len(energy)
    if mode=='intact':
        return state[-1]
    if mode=='constant':
        return 30*(t%2)
    if mode in DEPTH:
        n = min(t, DEPTH[mode])
        start, value = t-n, 0
    else:
        lag = int(mode[-1])
        if t < lag:
            return state[-1]
        start = t-lag+1
        value = update(state[start-1],energy[start])
    for i in range(start,t):
        value = update(value,energy[i])
    return value


def trial(lines, mode, site, rate, risk, fees, bite_size, cost, terrain, reference, probes):
    x, path, energy, state = Counter(), [], [], [0]
    hp, balance = 100, 30
    for t in range(192):
        step = tuple(map(int,next(lines).split()))
        src,stock,bad,fee,a,bite,extra,e,health,live,altered,*shadow = step
        r.require(src==site and 0<=a<=6 and 0<=stock<=159 and fee==fees[t]
                  and bad==risk[t//rate if rate else 0][site], 'fixture')
        row,col = divmod(site,32)
        site = ((row+(0,-1,0,1,0,0,0)[a])%32)*32+(col+(0,0,1,0,-1,0,0)[a])%32
        move = 1<=a<=4
        r.require(extra==(cost+terrain[site] if move else 0)
                  and bite==((1-2*bad)*min(stock,bite_size) if a==5 else 0)
                  and e==balance-fee-(a!=0)-extra+bite and health<=hp and live==(e>0 and health>0),
                  'physical ledger')
        factual = sign(state[-1])
        r.require(altered==(sign(signal(mode,energy,state))!=factual), 'alternating signal')
        if mode=='intact':
            for lag, value in zip(LAGS,shadow,strict=True):
                if t<lag:
                    r.require(value==-1, 'premature probe')
                    continue
                q = probes[lag]
                changed, other = divmod(value,8)
                r.require(changed==(sign(signal('lag'+str(lag),energy,state))!=factual)
                          and other<7 and (changed or other==a), 'shadow readout')
                if other!=a and not q['shadow_actions']:
                    q['first'], q['other'] = t, other
                q.update(shadow_eligible=1,shadow_input=int(energy[-lag]!=energy[1-lag]),
                         shadow_scores=changed,shadow_actions=int(a!=other),
                         intact_gather=int(a==5!=other),other_gather=int(other==5!=a))
        else:
            r.require(not shadow, 'unexpected probe')
            if not x['diverged']:
                r.require(t<len(reference) and reference[t][:4]==step[:4], 'common history')
                if a!=reference[t][4]:
                    r.require(t and altered,'first action')
                    x.update(diverged=1, first_change_sum=t)
                else:
                    r.require(step[:10]==reference[t], 'common outcome')
        x.update(ticks=1, risk=bad, good=int(bite>0), bad=int(bite<0), paid=fee, altered=altered,
                 earned=max(0,bite), lost=max(0,-bite), gathers=int(a==5), attack_attempts=int(a==6),
                 moves=int(move), travel=int(move)+extra)
        path.append(step[:10])
        energy.append(e)
        state.append(update(state[-1],e))
        hp,balance = health,e
        if not live:
            break
    x.update(alive=live, energy=e, health=hp, living_energy=e*live, net=e-30, gained=int(live and e>30))
    r.require(next(lines).split()==[b'end',*(str(x[k]).encode() for k in END)]
              and (mode=='intact' or x['diverged'] or path==reference), 'terminal counters')
    if mode.startswith('lag'):
        q = probes[int(mode[-1])]
        r.require(x['diverged']==bool(q['shadow_actions']) and (not x['diverged'] or
                  (x['first_change_sum']==q['first'] and path[q['first']][4]==q['other'])),
                  'first divergence vs intact shadow')
        x.update({k:q[k] for k in SHADOW})
    return x,path


def aggregate(lines, frame, sites, donors):
    terrain = frame[21696:22720]
    fees = [[int(fee_draw(SEED,i+5,t)<2) for t in range(192)] for i in range(4)]
    for index in range(3):
        danger = hazards(index)
        for rate in RATES:
            counts = {m:Counter() for m in MODES}
            for rank,(j,_) in enumerate(donors):
                def trait(locus):
                    return abs(unpack_from('<h',frame,249088+2*(512*locus+j))[0])
                for i,site in enumerate(sites):
                    r.require(next(lines).split()==[b'case',*(str(v).encode() for v in (index,rate,rank,i))],
                              'assignment')
                    ref, probes = [], {k:Counter() for k in LAGS}
                    for mode in MODES:
                        x, path = trial(lines,mode,site,rate,danger,fees[i],4+(trait(2)&3),
                                        1+(trait(1)&1),terrain,ref,probes)
                        if mode=='intact':
                            ref, base = path,x
                        for metric,label in [('alive','alive'),('living_energy','energy')]:
                            x['intact_'+label+'_up'] = int(base[metric]>x[metric])
                            x['intact_'+label+'_down'] = int(base[metric]<x[metric])
                        counts[mode].update(x)
            for mode,data in counts.items():
                yield dict(map=index,rate=rate,mode=mode,trials=64,**{k:data[k] for k in COLS[4:]})
    r.require(next(lines,None) is None,'trailing records')


def identities():
    return dict(design=r.digest(r.HERE/'isolated_loop.md'), driver=r.digest(Path(__file__)),
                native=r.digest(r.HERE/'isolated_loop.cpp'),
                parent=r.digest(r.HERE/'data/residual/readouts.csv'))


def validate(x, ref, mode):
    a,t = x['alive'],x['ticks']
    r.require(all(v>=0 for k,v in x.items() if k not in ('energy','health','net')) and
              x['gained']<=a<=64 and 192*a+64-a<=t<=192*64 and max(x['paid'],x['risk'])<=t and
              x['good']+x['bad']<=x['gathers'] and x['gathers']+x['moves']+x['attack_attempts']<=t and
              x['good']<=x['earned']<=7*x['good'] and x['bad']<=x['lost']<=7*x['bad'] and
              2*x['moves']<=x['travel']<=6*x['moves'] and x['energy']-30*64==x['net']==
              x['earned']-x['lost']-x['gathers']-x['paid']-x['travel']-x['attack_attempts'] and
              x['living_energy']>=a+30*x['gained'] and x['living_energy']-x['energy']<=9*(64-a),
              'aggregate physical ledger')
    r.require(x['diverged']<=64 and x['diverged']<=x['altered']<=t and
              x['diverged']<=x['first_change_sum']<=191*x['diverged'] and
              x['intact_alive_up']-x['intact_alive_down']==ref['alive']-a and
              x['intact_alive_up']<=x['intact_energy_up']<=ref['alive'] and
              x['intact_alive_down']<=x['intact_energy_down']<=a and
              x['intact_energy_up']+x['intact_energy_down']<=x['diverged'] and
              (x['diverged'] or all(x[k]==ref[k] for k in PHYSICAL)) and
              (mode!='intact' or not x['altered']), 'paired outcomes')
    if mode.startswith('lag'):
        lag = int(mode[-1])
        r.require(x['diverged']<=x['shadow_actions']<=x['shadow_scores']<=x['shadow_input']
                  <=x['shadow_eligible']<=ref['ticks'] and
                  x['shadow_eligible']>=ref['ticks']-lag*64 and
                  x['intact_gather']+x['other_gather']<=x['shadow_actions'] and
                  x['first_change_sum']>=lag*x['diverged'] and
                  bool(x['diverged'])==bool(x['shadow_actions']), 'lag probes')
    else:
        r.require(not any(x[k] for k in SHADOW),'unexpected probes')


def check(folder):
    parent_row()
    rec = r.assist.load(folder/'receipt.json')
    results = folder/'populations.csv'
    r.require(all(rec[k]==v for k,v in identities().items()) and rec['populations']==r.digest(results)
              and rec['main']['tape']==rec['alt']['tape'] and rec['main']['binary']!=rec['alt']['binary']
              and all(re.fullmatch('[a-f0-9]{64}',rec[m][k]) for m in ('main','alt')
                      for k in ('binary','sources','tape')), 'receipt')
    rows = audit.rows(results)
    r.require(len(rows)==3*len(RATES)*len(MODES),'coverage')
    cases = {}
    for i,row in enumerate(rows):
        index, rem = divmod(i,len(RATES)*len(MODES))
        rate, mode = RATES[rem//len(MODES)], MODES[rem%len(MODES)]
        r.require(list(row)==COLS and [row[k] for k in COLS[:4]]==[str(index),str(rate),mode,'64'],
                  'map, rate or mode')
        x = {k:int(row[k]) for k in COLS[4:]}
        cases[index,rate,mode] = x
        validate(x,cases[index,rate,'intact'],mode)
    totals = {str(s):{m:{k:sum(cases[i,s,m][k] for i in range(3)) for k in COLS[4:]}
                      for m in MODES} for s in RATES}
    return dict(origins=1, donors=16, maps=3, trials_per_cell=192, trials=len(rows)*64,
                decisions=sum(x['ticks'] for x in cases.values()), totals=totals)


def run(parent, work):
    r.require(not work.is_relative_to(r.REPO),'external directory required')
    source = parent/str(SEED)/'16-0'
    frame,sites,donors,payload = fixtures(source,parent_row())
    receipt = identities()
    private = work/'private'
    private.mkdir(parents=True,mode=0o700)
    # Compile both before starting the first world. Different native adapters
    # are expected, but the D4 source copies must agree across both builds.
    start = time.monotonic()
    for mode in ('main','alt'):
        with TemporaryDirectory(dir=work) as directory:
            exe = r.build(Path(directory),mode,'isolated_loop.cpp')
            listing = exe.with_suffix('.sources')
            ecology = [x for x in listing.read_text().splitlines() if 'examples/research/duet/d4/' in x]
            if mode=='main':
                expected = ecology
            r.require(ecology and ecology==expected, 'D4 source drift between builds')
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
    r.require(receipt['main']['tape']==receipt['alt']['tape'], 'private replay drift')
    with (private/'main').open('rb') as f:
        rows = list(aggregate(f,frame,sites,donors))
    out = work/'aggregate'
    out.mkdir()
    r.table(out/'populations.csv',rows)
    receipt['populations']=r.digest(out/'populations.csv')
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
