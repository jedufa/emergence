"""Recount external controls and test every qualifying archived genotype."""
import json
from . import capacity as c, extensions as e, probe as p, run as r


def reference(initial,kind):
    machine = None
    if kind=='four':
        machine = p.program(e.witness(initial))
    if kind in ('six','eight'):
        machine = c.witness(6 if kind=='six' else 8,initial)
    def score(mode,learn=1,test=1):
        return e.challenge(None,kind=None if machine else kind,initial=initial,
                           mode=mode,machine=machine,learn=learn,test=test)
    result = {mode:score(mode) for mode in e.MODES}
    result['lengths'] = {f'{a}_{b}':score('second',a,b)['paired'] for a,b in r.GAPS}
    if kind=='four':
        result['screen'] = p.assess(e.witness(initial))
    elif kind in ('six','eight'):
        result['signature'] = c.verify(len(machine),initial)
        result['after_change'] = c.stable_then_flip(machine)
    return result


def report():
    archive = json.loads((r.HERE/'results.json').read_bytes())['archive']
    hits = {int(g) for mode in archive.values() for cut in mode.values() for arm in cut.values()
            for group in arm['full'].values() for g,gaps in group.items() if [1,1] in gaps}
    return dict(archived={str(g):{mode:e.challenge(g,mode=mode) for mode in e.MODES}
                          for g in sorted(hits)},
                controls={str(i):{k:reference(i,k) for k in (*e.RIVALS,'four','six','eight')}
                          for i in p.SIGNS})


if __name__ == '__main__':
    data = report()
    p.check(data==json.loads((r.HERE/'controls.json').read_bytes()),'control drift')
    for initial,rows in data['controls'].items():
        for label,record in rows.items():
            print(initial,label,*[record[m]['answers'] for m in e.MODES])
