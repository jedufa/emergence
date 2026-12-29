"""One recorded life in the exposed colony with its original mutation and neighbors."""
import csv
import json
import argparse
import subprocess
import tempfile
from pathlib import Path
from . import natural as n
from .generate import BASE
from .ledger import check

FIELDS = ('tick slot state energy cue gathered net after sign mode paid_sign '
          'first birth death replacement').split()


def replay():
    raw,x = n.original(9300204)
    code = x['draw']
    text = n.instrument({9300204:code,9300249:n.original(9300249)[1]['draw']})
    edit = n.g.source.n.g.edit
    text = edit(text,'                    ++choices;',r'''                    if (o.life==532513) {
                        std::cerr<<"trace "<<tick+1<<' '<<j<<' '<<u<<' '<<x.energy
                            <<' '<<cue<<' '<<grab<<' '<<net<<' '<<dst<<' '<<x.sign
                            <<' '<<x.rule<<' '<<paid<<' '<<first<<' '<<(x.energy+net>=128)
                            <<' '<<(x.energy+net<=0)<<'\n';
                    }
                    ++choices;''')
    text = edit(text,'                    ++displaced;',r'''                    if(w[slot].life==532513) std::cerr<<"removed "<<tick+1<<'\n';
                    ++displaced;''')
    with tempfile.TemporaryDirectory() as work:
        source = Path(work)/'watch.cpp'
        source.write_text(text)
        exe = BASE.build(source.parent,True,source)
        run = subprocess.run([exe,'9300204','9300205'],capture_output=True,check=True)
        check(run.stdout==raw, 'ledger drift')
        events = run.stderr.decode().splitlines()
    removed = [int(x.split()[1]) for x in events if x.startswith('removed ')]
    rows = [dict(zip(FIELDS[:-1],map(int,x.split()[1:]),strict=True))
            for x in events if x.startswith('trace ')]
    table = n.machine(code,1)
    energy,state = 64,0
    for tick,r in enumerate(rows,261326):
        check((r['tick'],r['slot'],r['energy'],r['state'])==(tick,224,energy,state), 'continuity')
        gather,miss,hit = table[state][1+r['cue']]
        net = (6 if r['cue']==r['paid_sign'] else -10) if gather else -1
        state = hit if net>0 else miss
        energy += net
        check((r['gathered'],r['net'],r['after'],r['birth'],r['death'])==
              (gather,net,state,int(energy>=128),int(energy<=0)), 'choice')
        if energy>=128:
            energy-=64
        r['replacement'] = int(tick in removed)
    check(removed==[rows[-1]['tick']] or (not removed and (energy<=0 or
          rows[-1]['tick']==262144)), 'end')
    return rows


def intervention(rows):
    # Local readout without intervening in neighbors or future births.
    # After the next informative meal, redirect just its state update.
    table = n.machine(n.original(9300204)[1]['draw'],1)
    timeline = {r['tick']:r for r in rows}
    answers = {}
    for tick in (261376,261421):
        meal, following = timeline[tick],timeline[tick+1]
        check(meal['state']==0 and meal['cue']==meal['gathered']==1 and
              following['cue']==1 and following['energy']==meal['energy']+meal['net'],
              'unmatched test')
        actual = following['state']
        _,loss,gain = table[meal['state']][2]
        other = loss if meal['net']>0 else gain
        def payoff(state):
            take = table[state][2][0]
            net = (6 if following['sign']==1 else -10) if take else -1
            return dict(state=state,gather=take,net=net)
        left,right = payoff(actual),payoff(other)
        check(left['net']==following['net'] and left['gather']!=right['gather']
              and not following['first'], 'expression')
        answers[tick] = dict(energy=following['energy'],actual=left,opposite_update=right,
                            value=left['net']-right['net'])
    return answers


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--save')
    opt = p.parse_args()
    rows = replay()
    if opt.save:
        with open(opt.save,'w',newline='') as f:
            writer = csv.DictWriter(f,FIELDS,lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(interventions=intervention(rows),choices=len(rows),start=rows[0]['tick'],end=rows[-1]['tick'],
                          births=sum(r['birth'] for r in rows),net=sum(r['net'] for r in rows),
                          displaced=rows[-1]['replacement']),sort_keys=True,indent=2))
