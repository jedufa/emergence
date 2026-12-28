"""Trace forecasts, blind spots and follow-up observations in one completed mission."""
import argparse
import csv
import json
import sys
import zlib

from . import FILTERS, query


def _show(value):
    return '–' if value is None else str(value)


def _listing(result):
    rows = result['rows']
    print(f"{result['filter']}   {result['matched']} matched out of {result['starts']} founders"
          f"   offset {result['offset']}   showing {len(rows)}")
    print('index  seed        entry intact sust  structural        behavioral        queue   review    arms  studies')
    for r in rows:
        queue = 'miss' if r['combined_miss'] else _show(r['combined_rank'])
        studies = ','.join(r['studies']) or '–'
        if r['reference_misses']:
            studies += '   new in reference ' + ','.join(r['reference_misses'])
        if r['recovery_errors']:
            studies += f"   {r['recovery_errors']} recovery errors"
        print(f"{r['index']:5}  {r['seed']:10}  {r['living']:5} {_show(r['intact']):>6}"
              f" {_show(r['sustained']):>4}  {_show(r['structural']):17} {_show(r['behavioral']):17}"
              f" {queue:7} {_show(r['review']):9} {r['followup_arms']:4}  {studies}")


def _trace(result):
    f,r = result['founder'],result['survey']
    print(f"Founder {f['index']}   seed {f['seed']}   review {_show(f['review'])}")
    print(f"Development   {r['dev_ticks']} ticks   {r['dev_decisions']} decisions   "
          f"{r['living']} at entry   {result['observation']}")
    if not r['living']:
        print('Extinct before challenge. No survival forecasts or challenge observations.')
    else:
        print(f"Intact {r['end']}   sustained {r['restricted']}   changed scores {r['changed']}")
        for key,num,den,pred in [('structural','carriers','living','forecast'),
                                 ('behavioral','response_n','response_d','behavioral')]:
            ratio = f"{r[num]}/{r[den]}" if r[den] else 'no probes'
            print(f"{key:12} {ratio}   predicted {'survival' if r[pred] else 'loss'}   {f[key]}")
        for key,v in result['attention'].items():
            rank = f"rank {v['rank']}" if v['rank'] else 'outside'
            note = '   missed survivor' if v['missed_survivor'] else ''
            print(f"{key:12} {rank}   {v['size']} queue slots{note}")
    if result['case']:
        for hit in result['case']['findings']:
            print(f"Review   {hit['study']}   {hit['title']}   {hit['question']}")
    print(f"Follow-up   {f['followup_arms']} recorded arms")
    for stage,d in result['studies'].items():
        if d['status']!='measured':
            print(f"{stage:10} {d['status']}   {d.get('reason','')}".rstrip())
            continue
        print(f"{stage:10} {len(d['observations'])} arms   {d['report']}")
        if 'new_findings' in d:
            print('  Additional field findings   ' + (', '.join(d['new_findings']) or 'none'))
        for field in d.get('fields',[]):
            print(f"  {field['field']}   {field['short']} and {field['long']}   "
                  f"{field['control']}   {field['order']}")
        predictions = {p['observation']:p for p in d.get('forecasts',[])}
        for arm in d['observations']:
            extra = arm.get('wave','')
            prediction = predictions.get(arm['path'])
            if prediction:
                extra = f"{prediction['rule']} {prediction['verdict']}"
            if arm.get('target'):
                target = arm['target']
                extra = f"tick {target['tick']}   UID {target['uid']}   {target['copies']} copies"
            if stage in ('timing','recovery','repeat') and arm['params'][0]=='pulse':
                release = arm['stats']['release']
                extra = f"at release {release if release >= 0 else 'unobserved'}   {extra}"
            print(f"  end {arm['end']:3}   ticks {arm['ticks']:5}   {arm['path']}   {extra}".rstrip())


def main():
    parser = argparse.ArgumentParser(prog='python3 -B -m origins',description=__doc__)
    parser.add_argument('root',help='completed mission directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--seed',type=int,help='numeric world seed')
    mode.add_argument('--index',type=int,help='global founder index, starting at the plan’s first')
    mode.add_argument('--list',dest='group',choices=FILTERS,nargs='?',const='issues',help='default issues')
    parser.add_argument('--limit',type=int,default=20,help='rows per page, default 20')
    parser.add_argument('--offset',type=int,default=0,help='skip this many matching rows')
    parser.add_argument('--json',action='store_true',help='full machine-readable detail')
    args = vars(parser.parse_args())
    raw = args.pop('json')
    try:
        result = query(**args)
    except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError,zlib.error,csv.Error) as error:
        print('Cannot verify completed mission.',error,file=sys.stderr)
        return 2
    if raw:
        print(json.dumps(result,indent=2,allow_nan=False))
    else:
        print(f"{result['root']}   verified survey, accounting, attention and inbox")
        (_listing if 'rows' in result else _trace)(result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
