"""Measure order-dependent revaluation on every assigned pool."""
from argparse import ArgumentParser
from . import order, report as q


def run(repeat=False,write=False):
    base = q.g.HERE/'repeat' if repeat else q.g.HERE
    ids = q.g.g.REPEAT if repeat else q.g.g.IDS
    raw = q.l.read(base/'ledger',ids,rich=True)
    stats = {}
    for j,key in enumerate(q.ARMS):
        positive = {}
        tested = drawn = affected = carried = 0
        for i in ids:
            row = raw[i,j]
            hits = []
            for code,count in sorted(row['hist'].items()):
                tested += 1
                witness = order.search(code)
                if witness:
                    carried += count
                    affected += 1
                    selected = int(code == row['code'])
                    drawn += selected
                    hits.append(dict(witness,code=code,count=count,draw=selected))
            if hits:
                positive[str(i)] = min(hits,key=lambda h:(h['ticks'],-h['count'],h['code']))
        stats[key] = dict(tested=tested,draws=drawn,genomes=affected,
                          occupants=carried,pools=len(positive),witnesses=positive)
        print(key, tested, drawn, affected, carried, len(positive))
    q.r.save(base/'order.json',stats,write)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--write',action='store_true')
    opts=p.parse_args()
    run(opts.repeat,opts.write)
