"""Exploratory mirror and reset checks on the archived native scores."""
import csv
import json

from . import span as s
from ..living import reset

STOCKS = ('8', '16', '32', '64', 'abundant')
check = s.check


def shifted(table, keys, slope):
    # Patterns are always sought from the rest-favoring anchor to the
    # gather-favoring anchor. For a negative slope this reverses LEVELS.
    if slope < 0:
        table = {k: v[::-1] for k, v in table.items()}
    w = s.witness(table, keys, fixed_anchors=False)
    if w and slope < 0:
        w['levels'] = [s.LEVELS[0]+s.LEVELS[-1]-v for v in w['levels']]
    return w


def entries():
    s.source.verify()
    raw = (s.source.DATA/'entries.jsonl').read_bytes()
    check(s.entry.e.digest(raw) == s.entry.ENTRY_SHA, 'entry hash')
    for line, archive in zip(raw.splitlines(), s.source.n.assignments()[1], strict=True):
        item = json.loads(line)
        check(item['seed'] == archive['seed'], 'entry order')
        if item['person']:
            yield item, archive['capture']


def report():
    reset.verify()
    cases, profiles, splits = [], {}, []
    for item, cap in entries():
        person = item['person']
        m, q, _, genes, prefix, readings = s.resolution(cap, person['policy'])
        profiles[item['seed']] = person
        if s.screen(abs(m), q, 143) != 'permitted':
            continue
        model = s.native.Model(cap)
        envelopes = s.entry.envelope(model, prefix, person['energy'])
        free, fixed = map(s.sign_set, envelopes)
        pairs = list(s.history_pairs(genes, prefix, readings+person['bridge']))
        for stock in STOCKS:
            table = s.options(free, cap, genes, item, stock)
            for label, lag, states in [('free', None, free), ('fixed', None, fixed), *pairs]:
                hit = shifted(table, states, m)
                if hit:
                    cases.append(dict(seed=item['seed'], uid=person['uid'], stock=stock,
                                      slope=m, stage=label, lag=lag, witness=hit))
    with reset.DETAIL.open() as stream:
        for row in csv.DictReader(stream):
            seed, tick = int(row['seed']), int(row['first'])
            prefix = profiles[seed]
            cue = s.source.e.schedule(seed)[3][tick][0]*16
            slope = prefix['policy'][8::16]
            m = slope[5]-slope[0]
            table = {}
            for name in ('scores', 'reset_scores'):
                base = reset.values(row[name])
                check(base.index(max(base)) == int(row[name.replace('scores', 'action')]),
                      'historical action changed')
                table[name] = [s.native.winner([a+(level-cue)*b for a, b in zip(base, slope, strict=True)])
                               for level in s.LEVELS]
            hit = shifted(table, list(table), m)
            if hit:
                splits.append(dict(seed=seed, uid=prefix['uid'], stock=row['stock'],
                                   polarity=int(row['polarity']), step=tick, observed_cue=cue,
                                   slope=m, witness=hit))
    check(len(profiles) == 126, 'UID coverage')
    return dict(cases=cases, splits=splits, uids={k: len({c['seed'] for c in cases if c['stage'] == k})
                                                for k in ('free', 'fixed', 'wide', 'local')},
                split_uids=len({c['seed'] for c in splits}))


def verify(folder=s.entry.HERE, *, record=False):
    data = report()
    path = folder/'orientation.json'
    body = (json.dumps(data, sort_keys=True, indent=2)+'\n').encode()
    if record:
        s.entry.e.late.save(path, body)
    check(body == path.read_bytes(), 'orientation drift')
    return data


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true')
    data = verify(**vars(cli.parse_args()))
    print(data['uids'], data['split_uids'])
