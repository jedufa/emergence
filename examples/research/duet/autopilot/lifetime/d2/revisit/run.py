"""What does retrying a refused symbol cost, and when does it pay?"""
import argparse
from collections import Counter
import json

from . import select as s

r, require = s.r, s.require
EXTRA = ('slow','fast','stationary')
REFS = ('retry1','retry2','retry3','retry4')
FIELDS = ('ticks','net','gather','correct','bad_gathers','missed_good','recoveries','events','wait_total')


def series(name):
    if name in r.REGIMES:
        yield from r.schedules(name)
        return
    require(name in EXTRA,'unknown regime')
    for seed in range(64):
        stream = r.draws('revisit-'+name,seed)
        symbols = [x for _ in range(48) for x in r.shuffle(stream,range(4))]
        phases = []
        for x in range(4):
            if name == 'slow':
                a,b = (12+r.below(stream,8) for _ in range(2))
                phases.append([int(i>=a)+int(i>=a+b) for i in range(48)])
            elif name == 'fast':
                items = []
                index = 0
                while len(items)<48:
                    items.extend([index]*(3+r.below(stream,5)))
                    index += 1
                phases.append(items[:48])
            else:
                phases.append([0]*48)
        for mask in range(16):
            seen = [0]*4
            row = []
            for x in symbols:
                p = phases[x][seen[x]]
                row.append((x, ((mask>>x)&1) ^ (p&1), x, p))
                seen[x] += 1
            yield row


def competitors():
    winners = json.loads((s.HERE/'selected.json').read_text())
    out = {}
    for k,item in winners.items():
        machine = s.table(int(k),item['code'])
        require(list(map(list,machine))==item['choices'],'state table')
        for mode in ('local','pooled','masked'):
            out[mode+k] = machine,mode
    return out


def actions(machine, mode, row):
    state = [0]*4
    chosen = bytearray()
    for x,good,_,_ in row:
        index = 0 if mode=='pooled' else x
        take,loss,gain = machine[state[index]]
        chosen.append(take)
        state[index] = gain if take and good and mode != 'masked' else loss
    return bytes(chosen)


def reference(delay,row):
    """Fixed refusal count independent of the selected state machine."""
    due = [0]*4
    result = bytearray()
    for x,good,_,_ in row:
        gather = not due[x]
        result.append(gather)
        if gather and not good:
            due[x] = delay
        elif not gather:
            due[x] -= 1
    return bytes(result)


def analyze(row,take):
    """Count a new event only on a bad-to-good transition of the same symbol."""
    last = [None]*4
    wait = [None]*4
    delays = []
    events = bad = missed = hits = 0
    for (x,g,_,_),a in zip(row,take,strict=True):
        if not g:
            wait[x] = None
        elif last[x]==0:
            events += 1
            wait[x] = 0
        if wait[x] is not None:
            if a:
                delays.append(wait[x])
                wait[x] = None
            else:
                wait[x] += 1
        last[x] = g
        bad += a and not g
        missed += g and not a
        hits += (a == g)
    require(hits+bad+missed==len(row),'miss count')
    net = 5*sum(take)-12*bad-len(row)
    return (len(row),net,sum(take),hits,bad,missed,len(delays),events,sum(delays)),delays


def compare(name):
    machines = competitors()
    size = 16 if name in EXTRA else 4
    nets,diffs,totals,hists = {},Counter(),{},{}
    for i,row in enumerate(series(name)):
        runs = {k:actions(machine,mode,row) for k,(machine,mode) in machines.items()}
        runs['rest'] = bytes(len(row))
        runs['always'] = bytes([1])*len(row)
        runs['permanent'] = reference(len(row),row)
        for j,k in enumerate(REFS,1):
            runs[k] = reference(j,row)
        for k,tape in runs.items():
            counts,delays = analyze(row,tape)
            if k not in totals:
                totals[k] = Counter()
                hists[k] = Counter()
                nets[k] = []
            totals[k].update(dict(zip(FIELDS,counts,strict=True)))
            hists[k].update(delays)
            if i%size==0:
                nets[k].append(0)
            nets[k][-1] += counts[1]
            if k.startswith('local'):
                for ref in (*REFS,'permanent','always','rest'):
                    if tape != runs[ref]:
                        diffs[k,ref] += 1
    require(i+1==(1024 if size==16 else 512),'missing tape')
    best = max(REFS,key=lambda key: totals[key]['net'])
    result = {}
    for k,counts in totals.items():
        d = [x-y for x,y in zip(nets[k],nets[best],strict=True)]
        require(sum(d)==counts['net']-totals[best]['net'],'difference drift')
        require(sum(hists[k].values())==counts['recoveries']<=counts['events'],'event counts')
        item = dict(counts)
        item['delay_histogram'] = {str(n):hists[k][n] for n in sorted(hists[k])}
        item['win_tie_loss_vs_best_delay'] = [sum(x>0 for x in d),d.count(0),sum(x<0 for x in d)]
        item['mean_difference_per_tape'] = sum(d)/(i+1)
        if k.startswith('local'):
            item['same_actions'] = [ref for ref in (*REFS,'permanent','always','rest')
                                    if not diffs[k,ref]]
        result[k] = item
    return dict(tapes=i+1, grouped_by=size,best_fixed_retry=best,rows=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    out = {}
    for name in (*r.REGIMES,*EXTRA):
        block = compare(name)
        out[name] = block
        rows = block['rows']
        print(name,block['best_fixed_retry'],[rows[k]['net'] for k in
              ('local1','local2','local3','local4','local5','masked4','pooled4')],
              rows['local4']['recoveries'],rows['local4']['events'],flush=True)
    path = s.HERE/'results.json'
    if args.record:
        with path.open('x') as out_file:
            out_file.write(json.dumps(out,indent=2)+'\n')
    require(out==json.loads(path.read_text()),'result drift')


if __name__ == '__main__':
    main()
