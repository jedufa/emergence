"""Estimate the marked-family effect of bit 90 on two backgrounds."""
import argparse
from . import generate as g
from ... import report as old

check=old.check
KEYS={'present':'present','terminal':'terminal','births':'births','net':'net',
      'resident_gain':'resident_b_loss','gain_site':'b_loss_site',
      'edited':'edited','resident_gap':'resident_gap','gap_site':'gap_site'}
NAMES=('original','bit90','bit67','both')


def effect(pairs):
    def delta(k):
        return old.r.interval([a[k]-b[k] for a,b in pairs])
    wins=sum(a['present']>b['present'] for a,b in pairs)
    losses=sum(a['present']<b['present'] for a,b in pairs)
    sign=old.g.p.l.census.paired(wins,losses,len(pairs))
    return dict(sign=sign,**{k:delta(k) for k in ('present','terminal','births','net')})


def audit(pairs):
    unexposed=wins=losses=0
    for a,b in pairs:
        check(bool(a['gain_site'])==bool(b['gain_site']),'first B access mismatch')
        if not a['gain_site']:
            unexposed+=1
            check(all(a[k]==b[k] for k in a if k!='variant'),'divergence without access')
        if not (a['resident_gain'] or b['resident_gain']):
            wins+=a['present']>b['present']
            losses+=a['present']<b['present']
    return dict(no_family_lookup=unexposed,wins_without_resident_lookup=wins,
                losses_without_resident_lookup=losses)


def describe(worlds):
    out={}
    for gate,arm in enumerate(old.g.p.ARMS):
        quads=[v[4*gate:4*gate+4] for v in worlds]
        totals={}
        for i,k in enumerate(NAMES):
            totals[k]={lbl:sum(v[i][key] for v in quads) for key,lbl in KEYS.items()}
            totals[k]['exposed']=sum(v[i]['resident_gain']>0 for v in quads)
        results={'totals':totals,
                 'audit':[audit([(v[i+1],v[i]) for v in quads]) for i in (0,2)]}
        for name,a,b in [('bit90_minus_original',1,0),('both_minus_bit67',3,2),
                         ('bit67_minus_original',2,0),('both_minus_bit90',3,1)]:
            results[name]=effect([(v[a],v[b]) for v in quads])
        results['interaction']=old.r.interval([d['present']-c['present']-b['present']+a['present']
                                               for a,b,c,d in quads])
        out[arm]=results
    out['after_minus_between']=old.r.interval(
        [(v[5]['present']-v[4]['present'])-(v[1]['present']-v[0]['present']) for v in worlds])
    return out


def report(folder=g.HERE/'ledger',write=False):
    first=old.baseline(folder)
    check(first==old.baseline(old.g.HERE/'ledger'),'baseline coherence')
    blocks=[old.block(folder,i,start=g.START,fields=g.FIELDS) for i in range(4)]
    rows=[row for vectors,_ in blocks for row in vectors]
    n=len(rows)//2
    halves=[describe(rows[:n]),describe(rows[n:])]
    combined=describe(rows)
    def primary(result):
        return result['after']['bit90_minus_original']
    passed=(all(primary(h)['present']['mean']>0 for h in halves)
            and primary(combined)['sign']['p']<.05)
    result=dict(baseline=first,sha256=[x for _,x in blocks],halves=halves,combined=combined,
                primary_passed=passed)
    old.g.g.family.r.save(folder/'results.json',result,write)
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--write',action='store_true')
    x=report(write=a.parse_args().write)
    for name in old.g.p.ARMS:
        print(name,[x['combined'][name]['totals'][k]['present'] for k in NAMES])
    print(x['primary_passed'])
