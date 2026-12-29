"""Check the pooled public findings, optionally reproducing them in private temporary storage."""
import argparse
from collections import Counter
import json

from . import amount, edits, history as h, native, transfer

HERE = native.HERE
check = native.check
PROTOCOL = 'duet.retention.parentage.contrast.aggregate.v1'

# Only the fixed scalar counts below and whole-study digests can be released.
FIELDS = {
    'coverage': ('actors events decisions substitutions earlier unchanged merged target '
                 'tied_changes long_cases longest_delay'),
    'parentage': ('actual_births alternative_births same_partner_actor_pairs unchanged_other_pairs '
                  'payment_cases gain_cases neighbor_tests neighbor_earlier neighbor_target'),
    'transfer': ('evaluated winners scores earlier gather_only handoffs same_row alternates '
                 'doubled tripled prior_score_changes longest_unchanged_scores'),
    'sensitivity': ('amount_tests earlier unchanged merged target tied_changes thresholds_met '
                    'selected_opportunities selected_responses other_opportunities other_responses '
                    'short_opportunities short_responses'),
}


def compare(circuit, trace, probes, cases, payment, transfers):
    actual = trace[-1].pay
    for start, trial in cases.items():
        transfer.analyze(circuit, trace, start, trial, transfers)
        old = trace[start-1].pay
        payment['payment_cases' if old.parent else 'gain_cases'] += 1
        for direction in (-1, 1):
            side = edits.first(circuit, trace, start, old.balance+direction)
            payment['neighbor_tests'] += 1
            payment['neighbor_earlier'] += int(side.result == 'A')
            payment['neighbor_target'] += int(side.result == 'P')

    # Check all single-tick copies, including the two short comparisons.
    partners = set()
    for edit in probes.values():
        if isinstance(edit, h.Edit):
            unaffected = [sorted(x[1:] for x in group if circuit.uid not in x[1:])
                          for group in edit.families]
            check(unaffected[0] == unaffected[1], 'different unrelated parents')
            check(edit.pay.parent != actual.parent, 'mismatched parent outcome')
            branch = actual if actual.parent else edit.pay
            partners.add(branch.a if branch.b == circuit.uid else branch.b)
    check(len(partners) == 1, 'different partners among copies')
    payment['unchanged_other_pairs'] += 1
    payment['actual_births' if actual.parent else 'alternative_births'] += 1
    return partners.pop()


def analyze(raw):
    """Private in-memory analysis. Return only the declared pooled integer counts."""
    circuits, traces, endpoints = h.parse(raw)
    coverage, payment, transfers, sensitivity = (Counter() for _ in range(4))
    coverage.update(actors=len(circuits), events=len(endpoints), decisions=sum(map(len,traces.values())))
    records, partners = [], set()
    for tick, uid in h.TARGETS.items():
        c = circuits[uid]
        trace = traces[uid][:tick-h.BORN[uid]]
        probes = endpoints[tick]
        counts, rows, cases = edits.event(c, tick, trace, probes)
        records.extend(rows)
        coverage['substitutions'] += len(probes)
        for tag, key in [('M','merged'),('A','earlier'),('C','unchanged'),
                         ('P','target'),('tied_change','tied_changes')]:
            coverage[key] += counts.get(tag, 0)
        coverage['long_cases'] += len(cases)
        coverage['longest_delay'] = max(coverage['longest_delay'], len(trace)-1-min(cases))
        mate = compare(c, trace, probes, cases, payment, transfers)
        payment['same_partner_actor_pairs'] += int((uid,mate) in partners)
        partners.add((uid,mate))
        amount.evaluate(c, trace, probes, cases, sensitivity)
    edits.verify_representatives(records)
    return {name: {key: counts[key] for key in FIELDS[name].split()}
            for name, counts in zip(FIELDS, (coverage,payment,transfers,sensitivity), strict=True)}


def validate(result):
    check(set(result) == {'protocol', 'counts', 'hashes'} and result['protocol'] == PROTOCOL,
          'unexpected public fields')
    hashes = result['hashes']
    check(set(hashes) == {'main', 'alt', 'observations'} and hashes['main'] != hashes['alt']
          and all(isinstance(value, str) and len(value) == 64 and
                  set(value) <= set('0123456789abcdef') for value in hashes.values()), 'source digests')
    rows = result['counts']
    check(set(rows) == set(FIELDS), 'unexpected count groups')
    for name, allowed in FIELDS.items():
        check(set(rows[name]) == set(allowed.split()) and
              all(type(x) is int and 0 <= x < 10**6 for x in rows[name].values()), 'nonaggregate field')
    c, p, t, s = (rows[k] for k in FIELDS)
    check(c['actors'] == len(h.BORN) and c['events'] == len(h.TARGETS) and
          c['decisions'] == sum(h.LAST[uid]-start for uid,start in h.BORN.items()), 'archive scope')
    check(c['substitutions'] == sum(c[k] for k in ('merged','earlier','unchanged','target')) and
          c['long_cases'] <= c['target'], 'stale denominators')
    check(p['actual_births']+p['alternative_births'] == c['events'] and
          p['payment_cases']+p['gain_cases'] == c['long_cases'] == s['selected_opportunities'] and
          p['neighbor_tests'] == 2*c['long_cases'], 'parent denominators')
    check(t['scores'] <= t['winners'] <= t['evaluated']-t['earlier'] and
          t['doubled']+t['tripled'] <= t['alternates'] <= c['long_cases'], 'transfer denominators')
    check(s['amount_tests'] == sum(s[k] for k in ('merged','earlier','unchanged','target')) and
          s['merged'] == sum(s[k+'_opportunities'] for k in ('selected','other','short')),
          'omission denominators')


def verify(replay=False):
    result = json.loads((HERE/'results.json').read_bytes())
    validate(result)
    if replay:
        recomputed = dict(protocol=PROTOCOL, **native.replay())
        validate(recomputed)
        check(result == recomputed, 'private replay differs from aggregate findings')
    return result['counts']


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true')
    counts = verify(**vars(cli.parse_args()))
    print(PROTOCOL, counts['coverage'], counts['transfer'])
