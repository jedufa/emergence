"""Reproduce the five verified transfer panels and account separately for two incidents."""
import argparse
import json
from pathlib import Path

from . import evidence as e
from .first import scan
from ..lineage import session as legacy

v, check, HERE = e.v, e.check, e.d.HERE
DONE = e.ORDER[:5]


def incident(plan, attempt):
    v.check_failed(plan, attempt)
    return dict(observed=attempt['updated_at'], reason=attempt['terminal_reason'],
                rows=attempt['rows'], charged_seconds=attempt['performance']['charged_gpu_seconds'])


def account(folder=None):
    old, panels, intersections = e.verify(folder)
    check(set(DONE) == panels.keys(), 'different session')
    check(intersections == dict(WC=1, RC=1, WF=0, RF=0), 'withdrawal mismatch')
    status, proposed = scan.audit()
    check(status == dict(steps=[], bracket=[38,792], unreconciled=['seek_415'])
          and proposed is None, 'search status')
    failed, identities = {}, {r['native_plan_sha256'] for p, r in panels.values()}
    check(len(identities) == len(DONE), 'repeat completed plan')
    for root, name in ((HERE, 'half_wc'), (scan.HERE, 'seek_415')):
        paths = list((root/'attempts').glob('*.json'))
        check([p.stem for p in paths] == [name] and not (root/'data'/paths[0].name).exists(),
              'different incident set')
        p, r = v.read(root/'plans'/paths[0].name), v.read(paths[0])
        failed[name] = incident(p, r)
        check(r['native_plan_sha256'] not in identities, 'alias for observed plan')
        identities.add(r['native_plan_sha256'])
    verified = legacy.count([panels[k] for k in DONE])
    check(verified['assignments'] == 215040, 'session row count')
    verified['charged_seconds'] = sum(r['performance']['charged_gpu_seconds'] for _, r in panels.values())
    return dict(verified=verified, intersections=intersections, search=status, incidents=failed,
                completed={k:panels[k][1]['updated_at'] for k in DONE},
                structural_pairs_at_5120=sum(len(panels[k][0]['arms'])-1 for k in DONE[1:]),
                earlier_completed=sum(r['state'] == 'completed' for _, r in old.values()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exports', type=Path)
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    result = account(args.exports)
    raw = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(raw)
    else:
        check(raw == (HERE/'session.json').read_bytes(), 'accounting drift')
    print(result['verified'])
