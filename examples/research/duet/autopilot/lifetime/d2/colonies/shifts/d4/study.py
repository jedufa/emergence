"""Measure portability across map and clock changes. No simulator is invoked."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

from . import choice
from .reconstruct import SETTINGS, COHORTS, RULES, source_rows, require, unique
from .uncertainty import wilson, compare

HERE = Path(__file__).resolve().parent
SHORT = ('latest','two')
TERMS = ('intake','actions','charges','terminal')


def decode(raw):
    rows = []
    for r in csv.DictReader(raw.decode().splitlines()):
        rows.append({k:v if k in ('block','setting','motif') else int(v) for k,v in r.items()})
    return rows


def encode(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def panel(rows):
    keyed = unique(rows,('seed','setting'))
    seeds = sorted({r['seed'] for r in rows})
    require(len(seeds)==161 and set(keyed)=={(s,k) for s in seeds for k in SETTINGS},
            'settings incomplete')
    out = []
    for s in seeds:
        group = [keyed[s,k] for k in SETTINGS]
        for field in ('block','motif','private','survived','births384','births288','hazards'):
            require(len({r[field] for r in group})==1,'metadata mismatch')
        for r in group:
            require(sum(r[k] for k in TERMS)==min(r[k+'_margin'] for k in SHORT),
                    'energy accounting')
            require(all(r[k+'_actions'] or r[k+'_margin']==0 for k in SHORT),'path mismatch')
        out.append(group)
    return out


def win(r, extra=False, survival=False, unpaid=False):
    if survival and min(r[k+'_survival'] for k in SHORT)<0:
        return False
    if extra and min(r['silent_margin'],r['opposite_margin'])<=0:
        return False
    return all(r[k+'_margin']+(r[k+'_debit'] if unpaid else 0)>0 for k in SHORT)


def flags(group,**options):
    return tuple(int(win(r,**options)) for r in group)


def changed(r,stage):
    return all(r[arm+'_'+stage]>0 for arm in SHORT)


def signs(values):
    values = list(values)
    return [sum(x>0 for x in values),values.count(0),sum(x<0 for x in values)]


def profile(groups, **options):
    bits = [flags(g,**options) for g in groups]
    anchored = [p for p in bits if p[0]]
    def counts(items):
        return [sum(p[j] for p in items) for j in range(4)]
    return dict(origins=len(bits), successes=counts(bits), among_anchor=counts(anchored),
                any=sum(map(any,bits)),every=sum(map(all,bits)))


def sensitivity(groups, field):
    keys = sorted({g[0][field] for g in groups})
    runs = [compare([flags(g) for g in groups if g[0][field]!=key],False) for key in keys]
    return [[min(vals),max(vals)] for vals in zip(*runs)]


def setting(rows):
    def sum_col(items, key):
        return sum(r[key] for r in items)
    winners = [r for r in rows if win(r)]
    totals = [sum_col(rows,k) for k in TERMS]
    wins = [sum_col(winners,k) for k in TERMS]
    return dict(
        living_margin=sum(totals),terms=totals,winning_terms=wins,
        latest_stronger=sum(r['latest_margin']<r['two_margin'] for r in rows),
        remove_fees_lost=sum(win(r) and not win(r,unpaid=True) for r in rows),
        remove_fees_gained=sum(not win(r) and win(r,unpaid=True) for r in rows),
        planned=[sum_col(rows,'stationary_bad'),len(rows)*768,sum_col(rows,'stationary_changes')],
        realized=[sum_col(rows,'risk'),sum_col(rows,'ticks'),sum_col(rows,'alive')],
        opportunity=[sum(changed(r,k) for r in rows) for k in ('scores','actions')],
        eligible=sum(r['eligible']>0 for r in rows),switched=sum(r['switched']>0 for r in rows))


def describe(groups):
    patterns = [flags(g) for g in groups]
    anchor = [g for g in groups if win(g[0])]
    actionable = [g for g in groups if changed(g[0],'actions')]
    alternatives = {'survival':dict(survival=True),'extra':dict(extra=True),
                    'joint':dict(extra=True,survival=True),'without_paid':dict(unpaid=True)}
    subsets = {'anchor_both_path_changes':actionable,
               'both_scores_no_both_paths':[g for g in groups
                                            if changed(g[0],'scores') and not changed(g[0],'actions')],
               'not_both_scores':[g for g in groups if not changed(g[0],'scores')],
               'without_original_survivors':[g for g in groups if not g[0]['survived']]}
    for motif in ('narrow','wide','none'):
        subsets[motif] = [g for g in groups if g[0]['motif']==motif]
    for name,predicate in [('no_private',lambda n:n==0),('some_private',lambda n:0<n<16),
                           ('all_private',lambda n:n==16)]:
        subsets[name] = [g for g in groups if predicate(g[0]['private'])]
    for name,change in [('lower',-1),('same',0),('higher',1)]:
        def direction(g):
            delta = g[1]['stationary_bad']-g[0]['stationary_bad']
            return (delta>0)-(delta<0)
        subsets['exposure_'+name] = [g for g in groups if direction(g)==change]
    activity = {stage:Counter(sum(changed(r,stage) for r in g) for g in groups)
                for stage in ('scores','actions')}
    stages = {}
    for j,key in enumerate(SETTINGS):
        rows = [g[j] for g in groups]
        n = len(anchor)
        x = sum(win(g[j]) for g in anchor)
        stages[key] = dict(setting(rows),among_anchor_wilson=wilson(x,n) if j else None,
                           overall_wilson=wilson(sum(map(win,rows)),len(rows)),
                           anchor_signs={k:signs(g[j][k+'_margin'] for g in anchor) for k in RULES[1:]})
    motifs = Counter(''.join(map(str,p)) for p in patterns)
    return dict(
        activity={k:[a[i] for i in range(5)] for k,a in activity.items()},
        coverage=dict(assigned=1024, early_loss=1024-len(groups), entrants=len(groups),
                      settings=list(SETTINGS),isolated_trials=64*len(groups)*4*5),
        primary=compare(patterns),rates=profile(groups),patterns={f'{i:04b}':motifs[f'{i:04b}'] for i in range(16)},
        conditional=compare([flags(g) for g in actionable]),
        without_original_survivors=compare([flags(g) for g in subsets['without_original_survivors']]),
        sensitivity={k:sensitivity(groups,k) for k in ('block','seed')},
        alternative={k:profile(groups,**args) for k,args in alternatives.items()},
        subsets={k:profile(items) for k,items in subsets.items()},
        blocks={k:profile([g for g in groups if g[0]['block']==k]) for k in COHORTS},
        births={k:dict(anchor=signs(g[0][k] for g in anchor),
                       other=signs(g[0][k] for g in groups if not win(g[0])))
                for k in ('births384','births288')},
        settings=stages)


def study(source=None):
    raw = (HERE/'settings.csv').read_bytes()
    early = (HERE/'earlier.csv').read_bytes()
    expected = json.loads((HERE/'results.json').read_text())
    require(sha256(raw).hexdigest()==expected['csv_sha256'],'compact data mismatch')
    require(sha256(early).hexdigest()==expected['early_sha256'],'earlier data mismatch')
    if source:
        original, prior, hashes = source_rows(source)
        require(encode(prior)==early,'earlier data disagreement')
        require(hashes==expected['inputs'] and encode(original)==raw,'source disagreement')
    groups = panel(decode(raw))
    report = describe(groups)
    report['choice'] = choice.results(groups,decode(early))
    require(report==expected['report'],'analysis disagreement')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,help='D4 directory from the specified revision')
    answer = study(parser.parse_args().source)
    print(json.dumps(answer,indent=2,sort_keys=True))
