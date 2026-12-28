"""Read the family outcomes behind every adaptive probe after the study is sealed."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from prospect.sim import brief, read_data, require
from . import relay
from .engine import read, run


def timing(m, base, edited):
    p = m['parent']
    first = base['family'][p]['first_mating']
    later = edited['family'][p]['first_mating']
    target = m['tick']
    opportunity = bool(first and first['tick']==target)
    same = bool(opportunity and later and first['mate']==later['mate'])
    known = set(base['bystanders']['uids']) | {base['target'][k] for k in ('a','b')}
    delay = later['tick']-target if same else None
    return dict(parent=p,excluded_tick=target,base_first=first,edited_first=later,
                first_mating_at_target=opportunity,
                same_prior_partner=bool(same and first['mate'] in known),
                same_id_delay=delay,
                end_base=brief(base['branch'])['end'],end_edited=brief(edited['branch'])['end'])


def reading(pair, get):
    p = pair['parent']
    cells = []
    for kind in ('paid','free'):
        original = get(pair[kind])
        edited = get(relay.sense(pair,kind))
        a,b = original['receipt'],edited['receipt']
        require(a['after_'+p]==b['after_'+p] and a['sensor_'+p]!=b['sensor_'+p],
                'missing matched energy comparison')
        cells.append(dict(arm=pair[kind],balance=a['after_'+p],reading=a['sensor_'+p],
                          changed_reading=b['sensor_'+p],end=brief(original['branch'])['end'],
                          changed_end=brief(edited['branch'])['end']))
    flips = [bool(c['end'])!=bool(c['changed_end']) for c in cells]
    return dict(parent=p,comparisons=cells,both_flipped=all(flips))


def collect(root, report):
    """Keep automatic rank and every measured contrast, including failed exclusions."""
    rows = []
    for c in report['cases']:
        if not c['hit']:
            continue
        folder = root/'origins'/str(c['seed'])/c['group']
        def get(op,field=0):
            return read_data(folder/str(field)/(op+'.z'))
        probes = c['relays']
        row = dict(seed=c['seed'],uid=c['event']['uid'],classification=c['classification'],
                   readings=[reading(pair,get) for pair in probes['sensors']],exclusions=[])
        for m in probes['matings']:
            op = relay.block(m)
            entry = timing(m,get(m['base']),get(op))
            entry.update(base=m['base'],adjacent_tick=m['control'],
                         end_adjacent=c['ends'][relay.block(m,True)],repeats=[])
            for other in c['repeats']:
                if op in other['ends']:
                    f = other['field']
                    entry['repeats'].append(dict(field=f,end_intact=other['ends']['sham'],
                                                 **timing(m,get(m['base'],f),get(op,f))))
            row['exclusions'].append(entry)
        rows.append(row)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    a = cli.parse_args()
    fd = os.open(a.root,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
        result = run(a.root,a.jobs,audit=True)
        rows = collect(a.root,read(a.root/'report.json'))
        print(json.dumps(dict(report_sha256=result['revision'],cases=rows),indent=2,sort_keys=True))
    finally:
        os.close(fd)


if __name__=='__main__':
    main()
