"""Reconcile the selected endpoint cell and the earlier non-survivor with the birth ledger."""
from argparse import ArgumentParser
import json
from . import ancestry, order, generate as g
from .. import report as r, assay as a


def families(write=False):
    for key, life in json.loads((g.HERE/'lives.json').read_text()).items():
        pool=int(key)
        record=ancestry.replay(pool,birth_serial=life['life'])
        last=record['ancestry_id_born_end'][-1]
        a.check(record['code']==life['code'] and last[1]==life['birth'] and
                min(last[2],ancestry.END)==life['last'],'life')
        if not life['example']:
            a.check(record['rank']==record['draw_rank'],'rank')
        sign=1 if not life['example'] else life['example']['one']['cue']
        comparison=ancestry.background(record['versions'],sign)
        content=dict(ancestry=record,background=comparison,controlled=order.search(record['code']))
        r.save(g.HERE/f'ancestry-{key}.json',content,write)
        print(pool,record['generations'],record['edits'],comparison['tick'],
              comparison['bit'],record['counts']['ladders'],flush=True)


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    families(cli.parse_args().write)
