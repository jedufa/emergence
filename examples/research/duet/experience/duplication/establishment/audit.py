"""Offline cross-checks and summaries for the short paired experiment."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
from math import comb
from pathlib import Path
from statistics import median

if __package__:
    from . import run as r
else:
    import run as r

STAGES=r.COHORT[1:8]
TAIL=[k for k in r.EXTRA if k.startswith('tail_')]


def numbers(row):
    return {k:int(v) if k not in ('arm','cohort') and not k.endswith('_sha256') else v
            for k,v in row.items()}


def load(folder,seeds=r.SEEDS):
    source=r.archived() if seeds==r.SEEDS else {}
    panel=r.read(folder/'panel.csv')
    life=r.read(folder/'cohorts.csv')
    order=[(seed,arm) for seed in seeds for arm in r.ARM]
    assert [(int(x['seed']),x['arm']) for x in panel]==order
    assert [(int(x['seed']),x['arm'],x['cohort']) for x in life]==[
        (seed,arm,c) for seed,arm in order for c in r.COHORTS]
    for x in panel:
        if source and x['arm']=='copy':
            r.check(x,source[int(x['seed'])])
    g={(x['seed'],x['arm']):x for x in map(numbers,panel)}
    h={(x['seed'],x['arm'],x['cohort']):x for x in map(numbers,life)}
    return g,h


def validate(g,h):
    for (seed,arm),x in g.items():
        assert 0<x['ticks']<=4800 and (x['ticks']==4800 or not x['at4800'])
        assert x['births']<=256*x['ticks']
        assert x['ticks_2400']==min(2400,x['ticks']) and x['ticks_512']==min(512,x['ticks'])
        assert x['births']==x['births_2400']+x['late_births']
        assert x['two']<=x['one']<=x['births_2400']
        assert x['after_founders']==x['births_2400']-x['births_512']
        assert bool(x['first_both'])==bool(x['two'])
        assert x['gather_parents']==x['births_2400']+x['both_gather']-x['both_rest']
        assert x['late_parent']<=x['late_births'] and bool(x['late_births'])==bool(x['first_closed'])
        if x['first_closed']:
            assert 2401<=x['first_closed']<=4800
        assert x['below_births']<=x['near_pairs'] and x['below_births']<=x['births_512']
        assert bool(x['first_near'])==bool(x['near_ticks'])
        assert bool(x['first_below'])==bool(x['below_births'])
        assert sum(x[k] for k in TAIL)==x['ticks_2400']-x['last_early']
        for t in (512,2400):
            assert 256+x[f'births_{t}']-x[f'deaths_{t}']==x[f'at{t}']
        for t in (512,2400,4800):
            assert all(0<=x[f'{k}_{t}']<=x[f'at{t}'] for k in r.POP[1:])
        f,j,a=[h[seed,arm,c] for c in r.COHORTS]
        assert f['n']==256 and j['n']==x['births_512'] and a['n']==x['births_2400']
        assert not f['alive'] and not j['alive'] and a['alive']==x['at2400']
        assert f['children']+a['children']==2*x['births_2400']
        assert a['children']==x['one']+x['two']
        for y in (f,j,a):
            assert y['n']==sum(y[k] for k in STAGES)
            assert y['n']==sum(y[k] for k in ('alive','energy','health','age'))
            assert y['overlap']<=y['energy']+y['health']
            assert y['moved']<=y['attempted']<=y['n'] and y['gained']<=y['gathered']<=y['n']
            assert y['low_gained']<=y['low_gathered']<=y['low']
            assert y['low_energy']<=y['energy'] and y['low_54']<=y['low']
            assert y['parents']<=y['children'] and y['parents']<=y['gained']
        if arm=='copy':
            right=g[seed,'early54']
            assert not x['below_births']
            assert x['start_sha256']==right['start_sha256']
            assert x['first_near']==right['first_near']
            if not x['first_near']:
                # A changed cutoff can reclassify a failed opportunity
                # even if no alternative action-compatible pair exists.
                assert all(x[k]==right[k] for k in x if k!='arm' and k not in TAIL)


def sign(wins,losses):
    n=wins+losses
    if not n:
        return 1.0
    return float(min(1,Fraction(2*sum(comb(n,k) for k in range(min(wins,losses)+1)),2**n)))


def paired(g,seeds=r.SEEDS):
    output=[]
    for key in ('births_512','one','two','at512','at2400','late_births','late_parent','at4800'):
        pairs=[(g[s,'copy'][key]>0,g[s,'early54'][key]>0) for s in seeds]
        counts=Counter(pairs)
        win,loss=counts[False,True],counts[True,False]
        primary=key=='at4800'
        output.append(dict(endpoint=key,copy=counts[True,True]+loss,early54=counts[True,True]+win,
                           wins=win,losses=loss,both=counts[True,True],neither=counts[False,False],
                           ties=len(pairs)-win-loss,p_two_sided=sign(win,loss) if primary else ''))
    return output


def fate(x):
    return 'lost_open' if not x['at2400'] else 'lost_closed' if not x['at4800'] else 'alive'


def summarize(g,h,seeds=r.SEEDS):
    worlds=[]
    lives=[]
    tails=[]
    for arm in r.ARM:
        for group in ('all','lost_open','lost_closed','alive'):
            xs=[g[s,arm] for s in seeds if group=='all' or fate(g[s,arm])==group]
            if not xs:
                continue
            index=dict(arm=arm,group=group,worlds=len(xs))
            def count(key):
                return sum(bool(x[key]) for x in xs)
            summary=dict(index)
            for k in ('births_2400','one','two','after_founders','at512','at2400','late_births','late_parent',
                      'at4800','placed_2400','near_pairs','below_births'):
                summary['any_'+k]=count(k)
            for k in ('births_512','births_2400','after_founders','late_births','both_gather','both_rest',
                      'gather_parents','placed_2400','near_pairs','below_births'):
                summary['total_'+k]=sum(x[k] for x in xs)
            for k in ('ticks','first_birth','last_early','max_generation','at512','births_512','births_2400',
                      'at2400','negative_2400','rich_2400','bred_2400','gathered_2400','width_2400',
                      'late_births','first_closed','at4800'):
                # Absent events have no time. A zero population is always included.
                values=[x[k] for x in xs if x[k] or k not in ('first_birth','last_early','first_closed')]
                summary['median_'+k]=median(values) if values else ''
            worlds.append(summary)
            for cohort in r.COHORTS:
                ys=[h[x['seed'],arm,cohort] for x in xs]
                totals={k:sum(y[k] for y in ys) for k in r.COHORT}
                lives.append(dict(index,cohort=cohort,**totals,
                                  worlds_with_cohort=sum(y['n']>0 for y in ys),
                                  worlds_with_parent=sum(y['parents']>0 for y in ys),
                                  worlds_any_funded=sum(y['n']>y['low'] for y in ys)))
            if group=='lost_open':
                # Exclude the last mortality step when deciding the most
                # frequent remaining obstacle for each lost history.
                def busiest(x):
                    n=max(x[k] for k in TAIL[1:])
                    options=[k for k in TAIL[1:] if x[k]==n]
                    return options[0] if n and len(options)==1 else 'tie_or_none'
                counts=Counter(busiest(x) for x in xs)
                for k in TAIL+['tie_or_none']:
                    tails.append(dict(index,obstacle=k,steps=sum(x.get(k,0) for x in xs),
                                      worlds_most_frequent=counts[k]))
    return worlds,lives,tails


def archive_check():
    panel=r.read(r.HERE.parent/'relative/data/panel.csv')
    ref=r.archived()
    early={x['seed']:x for x in ref.values() if not int(x['at2400'])}
    assert len(early)==181 and not any(int(x['placed']) for x in early.values())
    output=[]
    for arm in ('copy','random','template','transfer'):
        rivals={x['seed']:x for x in panel if x['arm']==arm and not int(x['at2400'])}
        assert set(rivals)==set(early)
        keys=('prefix_sha256','entry_sha256','ticks','births','decisions','paid','growths','points')
        matches=sum(all(x[k]==rivals[s][k] for k in keys) for s,x in early.items())
        assert matches==len(early)
        output.append(dict(arm=arm,matched=matches,**{
            k:sum(int(x[k]) for x in rivals.values())
            for k in ('growths','eligible','placed','appended','moved','action_delta')}))
    return output


def details(g,seeds=r.SEEDS,checks=r.CHECKS):
    data={}
    for arm in r.ARM:
        xs=[g[s,arm] for s in seeds]
        lost=[x for x in xs if not x['at2400']]
        stopped=[x for x in xs if x['at2400'] and not x['at4800']]
        def stage(x):
            if not x['births_2400']:
                return 'no_birth'
            if not x['one']:
                return 'founder_parents_only'
            if not x['two']:
                return 'one_nonfounder_but_never_two'
            return 'two_nonfounders_but_stopped_by_512' if not x['after_founders'] else 'continued_after_512'
        data[arm]=dict(
            ticks=sum(x['ticks'] for x in xs),decisions=sum(x['decisions'] for x in xs),
            births=sum(x['births'] for x in xs),lost_open=len(lost),lost_closed=len(stopped),
            stage_at_early_loss=dict(Counter(stage(x) for x in lost)),
            early_losses_by_step={t:sum(x['ticks']<=t for x in lost)
                                  for t in (384,512,768,1024,1536,2048,2400)},
            early_worlds_with_growth=sum(x['growths']>0 for x in lost),
            early_worlds_with_points=sum(x['points']>0 for x in lost),
            eligible_growth_before_early_loss=sum(x['eligible'] for x in lost),
            worlds_eligible_before_early_loss=sum(bool(x['eligible']) for x in lost),
            early_extinction_range=[min(x['ticks'] for x in lost),max(x['ticks'] for x in lost)],
            early_lost_median_tail=median(x['ticks']-x['last_early'] for x in lost),
            gap_before_last_death_gt_200=sum(x['ticks']-x['last_early']>200 for x in lost),
            gate_one_sex=sum(x['at2400']>0 and x['negative_2400'] in (0,x['at2400']) for x in xs),
            gate_all_surviving_gathered=sum(x['at2400']>0 and x['gathered_2400']==x['at2400'] for x in xs),
            gate_no_living_parent=sum(x['at2400']>0 and not x['bred_2400'] for x in xs),
            late_extinction_median=median([x['ticks'] for x in stopped]) if stopped else None)
    pairs=[(g[s,'copy'],g[s,'early54']) for s in seeds]
    data['paired']=dict(
        early_prefix_changed=sum(x['prefix_sha256']!=y['prefix_sha256'] for x,y in pairs),
        more_births_at_512=sum(y['births_512']>x['births_512'] for x,y in pairs),
        fewer_births_at_512=sum(y['births_512']<x['births_512'] for x,y in pairs),
        simultaneous_54_birth_at_first_near=sum(bool(x['first_near']) and x['first_near']==y['first_below']
                                               for x,y in pairs),
        additional_4800_survival_after_early_loss=sum(not x['at2400'] and y['at4800']>0 for x,y in pairs),
        old_4800_survival_lost_by_2400=sum(x['at4800']>0 and not y['at2400'] for x,y in pairs))
    data['two_arm_ticks']=sum(data[k]['ticks'] for k in r.ARM)
    data['check_ticks']=sum(g[s,k]['ticks'] for s in checks for k in r.ARM)
    return data


def serialize(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def audit(folder,alternate=None,write=False,*,seeds=r.SEEDS,checks=r.CHECKS):
    if not __debug__:
        raise RuntimeError('Assertions required')
    g,h=load(folder,seeds)
    validate(g,h)
    worlds,lives,tails=summarize(g,h,seeds)
    pair=paired(g,seeds)
    results=details(g,seeds,checks)
    digests=[]
    for table in ('panel.csv','cohorts.csv'):
        selected=[x for x in r.read(folder/table) if int(x['seed']) in checks]
        payload=serialize(selected)
        if alternate is not None:
            assert payload==(alternate/table).read_bytes()
        digests.append(dict(file=table,rows=len(selected),sha256=sha256(payload).hexdigest()))
    tables={'worlds.csv':serialize(worlds),'lives.csv':serialize(lives),'tails.csv':serialize(tails),
            'paired.csv':serialize(pair),'details.json':(json.dumps(results,indent=2,sort_keys=True)+'\n').encode(),
            'alternate.csv':serialize(digests)}
    if seeds==r.SEEDS:
        tables['earlier.csv']=serialize(archive_check())
    for name,payload in tables.items():
        path=folder/name
        if write:
            if alternate is None:
                raise ValueError('Provide the alternate build for initial publication.')
            with path.open('xb') as f:
                f.write(payload)
        else:
            assert payload==path.read_bytes(),name
    print('All cohort, pairing and summary checks passed.')
    print('4,800 paired outcome',pair[-1])
    print('World ticks',results['two_arm_ticks'],'and',results['check_ticks'],'in alternate checks.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=r.HERE/'data')
    p.add_argument('--alternate',type=Path)
    p.add_argument('--write',action='store_true')
    opt=p.parse_args()
    audit(opt.folder,opt.alternate,opt.write)
