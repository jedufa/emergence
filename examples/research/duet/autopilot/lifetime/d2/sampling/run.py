"""Compare the sampling clocks on every prescheduled case, including terminal choices."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

from . import native as n, audit, ledger

check, e, HERE = n.check, n.e, n.HERE


def encode(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def compare(observed, expected):
    for arm in n.ARMS:
        steps, events = observed[arm]
        daily, clocks = expected[arm]
        check(events == clocks, 'absolute-date and countdown disagreement')
        for d, ref in zip(steps, daily, strict=True):
            check(all(d[k] == ref[k] for k in ref), 'scalar energy, action or mortality disagreement')
    check(audit.match(observed['full'], observed['reset']) ==
          ledger.match(expected['full'], expected['reset']), 'matched event disagreement')


def cases(original, costs, body, samples=None):
    ledger.verify_environment(costs, original)
    person, tables = original['person'], n.selection()
    maximum = 0
    events = iter(samples) if samples is not None else None
    for trial in n.TRIALS:
        regime, index = trial
        for sign in (-1, 1):
            series = [q == sign for q in n.schedule(*trial)]
            paths = {arm: ledger.play(person, costs, series, arm, tables) for arm in n.ARMS}
            if events is not None:
                key, s, observed = next(events)
                check((trial, sign) == (key, s), 'case order')
                compare(observed, paths)
            check(paths['full'][0] == paths['sham'][0], 'sham divergence')
            # Once the first gather pays, full and no-bit use identical waits.
            if sign == 1:
                check(paths['full'][0] == paths['no_bit'][0], 'unexpected good-start split')
            row = dict(regime=regime, index=index, sign=sign, body=body,
                       **ledger.match(paths['full'], paths['reset']))
            scores = {}
            for arm, path in paths.items():
                scores[arm] = data = ledger.measure(path, series, costs, person)
                maximum = max(maximum, data['live'])
                for field in ('net', 'live', 'survived'):
                    row[arm+'_'+field] = data[field]
                if arm != 'full':
                    # Supplementary endpoint through the earlier final choice.
                    k = min(len(paths['full'][0]), len(path[0]))
                    row[arm+'_common'] = (paths['full'][0][k-1]['after']-path[0][k-1]['after']
                                            if k else 0)
            yield row, scores
    check(maximum == costs['observed'] and (events is None or next(events, None) is None),
          'unused costs or extra observations')


def paired(cases, regime, body, arm):
    """Report raw pairs and weighted net sums separately."""
    subset = [r for r in cases if (regime in ('raw', 'equal') or r['regime'] == regime)
              and (not body or r['body'] == body)]
    weights = [8 if regime == 'equal' and r['regime'] == 'stationary' else 1 for r in subset]
    def delta(field):
        return [r['full_'+field]-r[arm+'_'+field] for r in subset]
    def total(values):
        return sum(d*w for d, w in zip(values, weights, strict=True))
    net, survival, exposure = delta('net'), delta('survived'), delta('live')
    return dict(regime=regime, body=body, arm=arm, pairs=len(subset), weight=sum(weights),
                net_delta=total(net), live_delta=total(exposure), survival_delta=total(survival),
                common_delta=total([r[arm+'_common'] for r in subset]),
                full_shorter=sum(d < 0 for d in exposure), full_longer=sum(d > 0 for d in exposure),
                wins=sum(d > 0 for d in net), ties=net.count(0), losses=sum(d < 0 for d in net),
                minimum=min(net), maximum=max(net),
                full_alone=sum(d > 0 for d in survival), other_alone=sum(d < 0 for d in survival),
                both=sum(r['full_survived'] and r[arm+'_survived'] for r in subset),
                neither=sum(not (r['full_survived'] or r[arm+'_survived']) for r in subset))


def witnesses(cases):
    return dict(cases=len(cases), first_gain=sum(bool(q['first_gain']) for q in cases),
                matched=sum(bool(q['loss']) for q in cases),
                different_action=sum(q['diverged'] for q in cases),
                both_retried=sum(q['both_retried'] for q in cases),
                same_loss=sum(bool(q['before']) for q in cases),
                wait16=sum(q['wait16'] for q in cases), wait6=sum(q['wait6'] for q in cases))


def artifacts(meta, conditions=None, inputs=None):
    archives, _ = n.base.anchors()
    check(meta == n.receipt(archives, meta['sources'], meta['transcript_sha256']), 'native receipt')
    references = (n.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()
    rows, totals, environments = [], {}, []
    for i, original in enumerate(map(json.loads, references)):
        samples = None
        if inputs is not None:
            archive, raw = inputs[i]
            check(archive == archives[i], 'archive order')
            samples = list(audit.inspect(archive, raw, original))
            costs = ledger.extract(samples, original)
        else:
            costs = conditions[i]
        environments.append(costs)
        for row, scores in cases(original, costs, i+1, samples):
            rows.append(row)
            for arm, values in scores.items():
                totals.setdefault((row['regime'], arm), Counter()).update(values)
    check(len(rows) == 136 and len(environments) == 4, 'incomplete sample')
    table = [dict(regime=key, arm=arm, **v) for (key, arm), v in totals.items()]
    groups = (*n.REGIMES, 'raw', 'equal')
    pairs = [paired(rows, regime, body, arm) for regime in groups
             for body in range(5) for arm in n.ARMS[1:]]
    contrasts = {q['arm']: q['net_delta'] for q in pairs
                 if q['regime'] == 'equal' and not q['body']}
    witness = {key: witnesses([q for q in rows if q['regime'] == key or key == 'raw'])
               for key in groups[:-1]}
    predicted = dict(action=witness['raw']['different_action'] > 0,
                     no_bit=contrasts['no_bit'] > 0, reset=contrasts['reset'] > 0)
    outputs = {'cases.csv': encode(rows), 'totals.csv': encode(table), 'pairs.csv': encode(pairs)}
    summary = dict(native=meta, environments=environments, witnesses=witness, predictions=predicted,
                   sha256={k:e.digest(v) for k, v in outputs.items()})
    outputs['results.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    return outputs


def evaluate(work):
    meta, inputs = n.read(work)
    return artifacts(meta, inputs=inputs)


def verify(work=None):
    if work is not None:
        outputs = evaluate(work)
    else:
        source = json.loads((HERE/'results.json').read_bytes())
        outputs = artifacts(source['native'], source['environments'])
    for name, body in outputs.items():
        check((HERE/name).read_bytes() == body, 'sampling evidence drift '+name)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, help='private two-build observations')
    args = cli.parse_args()
    verify(args.work)
    print('All paired sampling schedules verified.')
