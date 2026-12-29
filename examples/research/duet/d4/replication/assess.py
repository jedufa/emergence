"""Reconstruct the two prospective physical contrasts from the frozen tables."""
import json
from math import comb

from .. import audit, describe, run as r, structure
from ..follow import read


def test(a, b):
    r.require(a.keys() == b.keys() and len(a)==64, 'matched founders')
    wins = sum(a[x] and not b[x] for x in a)
    losses = sum(b[x] and not a[x] for x in a)
    n = wins+losses
    p = min(1., 2*sum(comb(n,k) for k in range(min(wins,losses)+1)) / 2**n)
    return dict(wins=wins,losses=losses,ties=len(a)-n,difference_pp=(wins-losses)*100/len(a),p=p)


def assess(parent):
    rows, review = read(parent, 'replication')
    r.require(describe.describe(parent, 'replication') == json.loads((parent/'behavior.json').read_text()),
              'behavioral summary drift')
    g = parent/'structure'
    r.require(structure.audit(parent,'replication',g)==json.loads((g/'audit.json').read_text()),
              'geometry summary drift')
    geo = audit.rows(g/'structure.csv')
    census = audit.rows(g/'census.csv')
    r.require([(x['seed'],x['layout'],x['active']) for x in census] ==
              [(x['seed'],x['layout'],x['entry_active']) for x in geo if int(x['entry_active'])],
              'census coverage')
    for x in census:
        r.require(0<=int(x['directional'])<=int(x['subtract'])<=int(x['nonempty'])<=int(x['active']),
                  'carrier counts')
    def live(data, key, label):
        return {x['seed']: int(x['active'])>0 for x in data if x[key]==label}
    static = live(rows,'arm','combined')
    original = live(rows,'arm','baseline')
    rapid = live(geo,'layout','rotating_scattered')
    tests = dict(combined_minus_baseline=test(static,original), rapid_minus_static=test(rapid,static))
    lo, hi = sorted(tests.values(), key=lambda x:x['p'])
    lo['holm'] = min(1.,lo['p']*2)
    hi['holm'] = max(lo['holm'],hi['p'])
    return dict(assigned=len(static), comparisons=tests, results=review['results_sha256'],
                structure=r.digest(g/'structure.csv'), census=r.digest(g/'census.csv'),
                design=r.digest(r.HERE/'replication/PROTOCOL.md'),
                carriers={k: [int(x['seed']) for x in census
                         if x['layout']==k and int(x['directional'])] for k in structure.LAYOUTS})


if __name__ == '__main__':
    print(json.dumps(assess(r.HERE/'data/replication'),indent=2,sort_keys=True))
