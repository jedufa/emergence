"""Descriptive behavior, exposure and matched diagnostics. One row per origin/arm."""
import argparse
import json
from math import log2, sqrt
from statistics import median

from . import run as r
from .follow import read


def interval(k, n):
    z = 1.95996398454
    p = k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [round(100*max(0, center-radius), 2), round(100*min(1, center+radius), 2)]


def decode(row):
    x = {k: int(v) for k, v in row.items() if k != 'arm' and not k.endswith('sha256')}
    # Frozen v1 row labels called action 6 'emit'. The W32 serial kernel
    # commits attack attempts. There is no voluntary scent action here.
    if 'emit' in x:
        r.require('attack_attempts' not in x, 'ambiguous action 6')
        x['attack_attempts'] = x.pop('emit')
    counts = [x[k] for k in 'rest move1 move2 move3 move4 gathers attack_attempts'.split()]
    n = x['decisions']
    r.require(all(v >= 0 for v in counts) and sum(counts) == n
              and x['good']+x['bad']+x['empty'] == x['gathers']
              and x['gathers_after_bad'] <= x['after_bad'] <= x['negative_experiences'] <= x['bad']
              and x['gathers_after_good'] <= x['after_good'] <= x['good']
              and x['bad'] <= x['risk'] <= n-x['good']
              and x['memory_changes'] <= x['sampled']
              and x['gather_rest_changes'] <= x['memory_changes']
              and x['relocated'] <= sum(counts[1:5]) and x['sites'] <= 1024
              and x['revisits'] <= x['good']+x['bad']
              and x['challenge_ticks'] == max(0, x['ticks']-57600)
              and (x['entry_active'] > 0) == (x['challenge_ticks'] > 0), 'ledger')
    x['action_entropy'] = -sum(v/n*log2(v/n) for v in counts if v)
    return x


def summarize(rows):
    live = [x for x in rows if x['entry_active']]
    n = len(rows)
    def count(k):
        return sum(x[k] > 0 for x in rows)
    def central(k):
        return round(median(x[k] for x in rows), 5)
    def rate(a, b):
        values = [x[a]/x[b] for x in live if x[b]]
        return round(median(values), 8) if values else None
    return dict(assigned=n, reproductive=count('births'), at2400=count('at2400'),
                at4800=count('at4800'), entry=len(live), survived=count('active'),
                survival_wilson_pct=interval(count('active'), n),
                median_ticks=central('ticks'), median_births=central('births'),
                median_action_entropy_bits=central('action_entropy'),
                median_distinct_harvest_sites=central('sites'),
                entrant_only=dict(occupied_hazard=rate('risk', 'decisions'),
                    returned_among_repeats=rate('returns', 'revisits'),
                    repeat_among_attempts=rate('revisits', 'gathers'),
                    gather_after_good=rate('gathers_after_good', 'after_good'),
                    gather_after_bad=rate('gathers_after_bad', 'after_bad'),
                    more_gather_after_bad=sum(x['gathers_after_bad']*x['after_good'] >
                                              x['gathers_after_good']*x['after_bad'] for x in live),
                    favors_more=sum(x['favors'] > x['avoids'] for x in live),
                    gain_more=sum(x['immediate_gain'] > x['immediate_loss'] for x in live),
                    median_longest_parent_path=median(x['max_depth'] for x in live) if live else None,
                    max_longest_parent_path=max((x['max_depth'] for x in live), default=None)))


def describe(root, cohort):
    rows, _ = read(root, cohort)
    report = {a: summarize([decode(x) for x in rows if x['arm'] == a]) for a in r.ARMS}
    report['independent_origins'] = {k: len({x['seed'] for x in rows if int(x[k])})
                                     for k in ('entry_active', 'active')}
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cohort', choices=r.COHORTS)
    args = cli.parse_args()
    print(json.dumps(describe(r.HERE/'data'/args.cohort, args.cohort), indent=2))
