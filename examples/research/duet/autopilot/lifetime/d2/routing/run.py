"""Blind evaluation of the eight frozen partitions with matched schedules."""
import argparse
from collections import Counter
import json

from . import select as s

require = s.require


def simulate(spec, row, treatment='intact', aligned=False):
    route,a,t = spec['route'],spec['A'],spec['T']
    cells,seen,phases = [0,0],[-1,-1],[-1,-1]
    result = Counter(net=0, correct=0, gathers=0, returns=0, stable=0, stable_hits=0)
    actions = []
    for tick,(x,good,context,phase) in enumerate(row):
        slot = (route >> x) & 1
        back = seen[slot] >= 0 and tick-seen[slot] > 8
        if treatment == 'sham' and back:
            cells = list(cells)
        if treatment == 'erase' and back:
            cells[slot] = 0
        # The direct heuristic uses the training partition by construction.
        if treatment == 'hand':
            require(slot == 1-x//2,'hand address')
            eat = int(x%2 == cells[slot])
        else:
            i = 4*cells[slot] + x
            eat = (a >> i) & 1
        delta = -1 + eat*(5 if good else -7)
        if treatment == 'hand':
            cells[slot] ^= int(eat and delta < 0)
        else:
            cells[slot] = (t >> (2*i+int(delta>0))) & 1
        hit = int(eat == good)
        actions.append(eat)
        result['ticks'] += 1
        result['correct'] += hit
        result['net'] += delta
        result['gathers'] += eat
        result[f'phase{phase}'] += hit
        result[f'count{phase}'] += 1
        result[f'c{context}_phase{phase}'] += hit
        result[f'c{context}_count{phase}'] += 1
        if back and aligned:
            result['returns'] += 1
            if phase == phases[slot]:
                result['stable'] += 1
                result['stable_hits'] += hit
        seen[slot],phases[slot] = tick,phase
    return result,bytes(actions)


def evaluate(regime,choices):
    chosen = choices['by_route'][choices['chosen']]
    methods = {f'route{i}':(spec,'intact') for i,spec in enumerate(choices['by_route'])}
    methods.update(full=(chosen,'intact'),sham=(chosen,'sham'),erase=(chosen,'erase'),
                   collapsed=(dict(chosen,route=0),'intact'),hand=(dict(chosen,route=3),'hand'))
    # Counter.update accumulates signed totals even if intermediate net is negative.
    totals = {k:Counter() for k in methods}
    per = {k:[] for k in methods}
    matched = {k:0 for k in methods}
    for i,series in enumerate(s.schedules(regime)):
        original = None
        for key,(spec,treatment) in methods.items():
            aligned = regime in ('packets','mixed','blocks') and spec['route']==3
            log,actions = simulate(spec,series,treatment,aligned)
            if key=='full':
                original = (log,actions)
            if key=='sham':
                require(original == (log,actions),'sham changed behavior')
            if treatment=='intact':
                require(s.score(spec['route'],spec['A'],spec['T'],series)==log['net'],
                        'ledger disagreement')
            totals[key].update(log)
            if i%4==0:
                per[key].append(0)
            per[key][-1] += log['net']
            if key != 'full':
                if original is None:
                    # Routes precede the selected entry in the presentation order.
                    continue
                matched[key] += sum(x != y for x,y in zip(actions,original[1],strict=True))
    require(len(per['full']) == 128 and i == 511,'incomplete schedules')
    for key, counts in totals.items():
        diffs = [x-y for x,y in zip(per['full'],per[key],strict=True)]
        require(counts['ticks']==49152==sum(counts[f'count{i}'] for i in range(3)), 'lost ticks')
        require(sum(diffs)==totals['full']['net']-counts['net'],'paired energy')
        counts['win_tie_loss_full'] = [sum(x>0 for x in diffs),diffs.count(0),sum(x<0 for x in diffs)]
        counts['full_advantage_per_tick'] = round(sum(diffs)/counts['ticks'],6)
        if key in ('sham','erase','hand','collapsed'):
            counts['action_differences'] = matched[key]
    return {key:dict(x) for key,x in totals.items()}


def report():
    choices = json.loads((s.HERE/'selected.json').read_text())
    require(len(choices['by_route'])==8 and choices['chosen']==max(
        range(8),key=lambda j:choices['by_route'][j]['net']), 'incorrect choice')
    return {k:evaluate(k,choices) for k in s.REGIMES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    out = report()
    path = s.HERE/'results.json'
    if args.record:
        with path.open('x') as stream:
            stream.write(json.dumps(out,indent=2)+'\n')
    require(out==json.loads(path.read_text()),'regime drift')
    for k,data in out.items():
        print(k, [(data[m]['net'],data[m]['correct']) for m in
                  ('full','route0','collapsed','erase','hand')],
              data['route0']['win_tie_loss_full'],data['full']['stable'],
              data['full']['stable_hits'],data['erase']['stable_hits'],data['hand']['action_differences'])


if __name__ == '__main__':
    main()
