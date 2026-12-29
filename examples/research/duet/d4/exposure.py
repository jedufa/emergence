"""Descriptive post hoc split by original survival and entry composition."""
from collections import Counter
from . import audit, run as r, second_panel as second


def summarize(root, base):
    groups={}
    for b in second.BLOCKS:
        def load_panel(name):
            return r.assist.load(base/name/b/'audit.json')['panel']
        paired=load_panel('parents')
        solitary=load_panel('second_panel')
        roster={x['seed']:x for x in audit.rows(root/b/'circuits.csv')
                if x['phase']=='entry' and x['arm']=='rotating_scattered'}
        end={x['seed']:bool(int(x['active'])) for x in audit.rows(root/b/'results.csv')
             if x['arm']=='rotating_scattered'}
        r.require(roster.keys()==end.keys() and len(end)==128 and
                  {s for s,v in roster.items() if int(v['alive'])}==paired.keys()==solitary.keys(),
                  'exposure panel')
        for s,row in paired.items():
            y=roster[s]
            composition='narrow' if int(y['narrow']) else ('wide_only' if int(y['wide']) else 'neither')
            status='survived' if end[s] else 'lost'
            energy=solitary[s]['grouped']['living']
            values=dict(energy=energy,alive=solitary[s]['grouped']['alive'],
                        high=row['384'],moderate=row['288'])
            for group in ('all',status,composition,status+'_'+composition):
                q=groups.setdefault(group,Counter())
                q.update(n=1,positive_both=int(energy>0 and values['high']>0))
                for key,v in values.items():
                    q[key]+=v
                    q[key+'_up']+=v>0
                    q[key+'_down']+=v<0
    return groups
