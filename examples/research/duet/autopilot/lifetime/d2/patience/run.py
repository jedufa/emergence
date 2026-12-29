"""Evaluate the frozen sampling rules and audit which histories changed waiting."""
import argparse
from collections import Counter
import json

from . import select as s

require = s.require


def tally(rule,row,treatment):
    net, trace = s.play(rule,row,treatment)
    charges = Counter(net=net, late_net=0, ticks=0, probes=0, bad=0, missed=0, good=0,
                      loss_with_prior=0, loss_without_prior=0, informative_delay=0)
    paid = False
    for i,take,delta,before,after,wait in trace:
        charges['ticks'] += 1
        charges['late_net'] += delta if i>=s.T//2 else 0
        charges['probes'] += take
        charges['bad'] += int(take and not row[i])
        charges['good'] += int(take and row[i])
        charges['missed'] += int(not take and row[i])
        if take and not row[i]:
            charges['loss_with_prior' if paid else 'loss_without_prior'] += 1
            charges['informative_delay'] += int(rule['cells'][2*(1-before)][1]!=wait)
        if delta>0:
            paid = True
    require(net==4*charges['good']-8*charges['bad']-(s.T-charges['probes']),'net')
    return charges,trace


def study(regime,choices):
    methods = {k:(v,'intact') for k,v in choices.items()}
    for name in ('sham','erase'):
        methods[name] = choices['full'],name
    methods.update(rest=(dict(initial=s.T,cells=[[0,0]]*4),'intact'),
                   retry3=(dict(initial=0,cells=[[0,3],[0,0]]*2),'intact'))
    totals = {k:Counter() for k in methods}
    nets = {k:[] for k in methods}
    for index,row in enumerate(s.tapes(regime,False)):
        for name,(rule,intervention) in methods.items():
            counts,trace = tally(rule,row,intervention)
            if name=='full':
                original = trace
            if name=='sham':
                require(original==trace,'sham changed action')
            totals[name].update(counts)
            if not index%2:
                nets[name].append(0)
            nets[name][-1] += counts['net']
    require(index==511,'test schedules')
    for name,rows in nets.items():
        gaps = [u-v for u,v in zip(nets['full'],rows,strict=True)]
        counts = totals[name]
        require(sum(gaps)==totals['full']['net']-counts['net'],'paired arithmetic')
        counts['win_tie_loss_full'] = [sum(x>0 for x in gaps),gaps.count(0),sum(x<0 for x in gaps)]
        counts['full_advantage_per_tick'] = round(sum(gaps)/counts['ticks'],7)
    return {k:dict(v) for k,v in totals.items()}


def report():
    choices = json.loads((s.HERE/'selected.json').read_text())
    for name,rule in choices.items():
        require(s.decode(rule['code'])==dict(initial=rule['initial'],cells=rule['cells']),
                'selection mismatch')
    tests = {name:study(name,choices) for name in s.TEST}
    pooled = {k:sum(tests[n][k]['net'] for n in s.TRAIN) for k in tests['slow']}
    ticks = sum(tests[n]['full']['ticks'] for n in s.TRAIN)
    margins = {name:round((pooled['full']-net)/ticks,7) for name,net in pooled.items()}
    return dict(pooled_net=pooled,pooled_ticks=ticks,advantage_per_turn=margins,domains=tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    result = report()
    path = s.HERE/'results.json'
    if args.record:
        with path.open('x') as out:
            out.write(json.dumps(result,indent=2)+'\n')
    require(result==json.loads(path.read_text()),'test drift')
    print(result['pooled_net'],result['advantage_per_turn'])
    for k,item in result['domains'].items():
        print(k,[item[m]['net'] for m in ('full','one_step','no_bit','erase','retry3')],
              item['no_bit']['win_tie_loss_full'],item['full']['loss_with_prior'],
              item['full']['loss_without_prior'])


if __name__ == '__main__':
    main()
