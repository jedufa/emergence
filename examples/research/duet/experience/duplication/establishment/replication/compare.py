"""Cross-check ordinary threshold histories against a completed outcome panel."""
import argparse
from pathlib import Path
if __package__:
    from .replicate import KEYS, HERE, run
else:
    from replicate import KEYS, HERE, run


def compare(path):
    if not __debug__:
        raise RuntimeError('Assertions required')
    source=[x for x in run.read(path) if x['arm']=='energy']
    baseline=[x for x in run.read(HERE/'data/panel.csv') if x['arm']=='copy']
    for rows in (source,baseline):
        assert [int(x['seed']) for x in rows]==KEYS
    extinct=0
    for a,b in zip(baseline,source,strict=True):
        keys=['prefix_sha256','at2400','at4800']
        if not int(a['at4800']):
            keys.extend('ticks decisions births paid growths points eligible checks'.split())
            assert a['end_sha256']==b['entry_sha256'],a['seed']
            extinct+=1
        for k in keys:
            assert a[k]==b[k],(a['seed'],k,a[k],b[k])
    print(f'All {len(source)} prefixes and early censuses matched the energy-only controls.')
    print(f'All {extinct} early extinction records matched the counters and terminal state.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',type=Path,nargs='?',default=HERE.parents[1]/'outcomes/data/panel.csv')
    compare(parser.parse_args().panel)
