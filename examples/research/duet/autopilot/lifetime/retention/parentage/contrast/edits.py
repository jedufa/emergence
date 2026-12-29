"""Audit all eligible stale substitutions before the selected endpoints."""
from collections import Counter
import csv

from . import history as h
from .native import HERE, check


def first(circuit, trace, start, replacement):
    """Use one-based reading indices. A changed reading first affects choice start+1."""
    check(1 <= start < len(trace) and replacement > 0, 'edit bounds')
    state = trace[start-1].state
    delta = replacement-trace[start-1].pay.balance
    states, scores = [], []
    for i in range(start, len(trace)):
        step = trace[i]
        state = circuit.advance(state, replacement if i == start else trace[i-1].pay.balance)
        offset = tuple(a-b for a, b in zip(state, step.state, strict=True))
        check(offset == circuit.response(i-start, delta) and max(map(abs, state)) < 1023,
              'impulse or clipping')
        states.append(state)
        if state == step.state:
            return h.Trial('M', i+1, states, scores)
        values = circuit.read(state, step.base)
        scores.append(values)
        if h.d.best(values)[0] != step.pay.act:
            return h.Trial('P' if i+1 == len(trace) else 'A', i+1, states, scores)
    return h.Trial('C', len(trace), states, scores)


def original(circuit, tick, trace, edit):
    """Recreate all fields of the older native parentage record."""
    step = trace[-1]
    a, b = step.pay, edit.pay
    vote = h.d.fifth(circuit.rows, step.state)[0]
    other = h.d.fifth(circuit.rows, edit.state)[0]
    fifth = int(h.d.exchange(step.scores, edit.scores, other-vote))
    return h.E(circuit.uid, tick, len(trace), circuit.width, edit.start, edit.ordinary,
               edit.stale, a.act, b.act, a.margin, b.margin, vote, other, fifth,
               a.alive, b.alive, a.child, b.child, a.births, b.births, a.ready,
               b.ready, a.intake, b.intake)


def event(circuit, tick, trace, probes):
    eligible = {i for i in range(2, len(trace)) if trace[i-2].pay.balance != trace[i-1].pay.balance}
    check(eligible == probes.keys(), 'substitution coverage')
    counts, records, cases = Counter(), [], {}
    for start in sorted(eligible):
        old = trace[start-1].pay.balance
        stale = trace[start-2].pay.balance
        trial = first(circuit, trace, start, stale)
        counts[trial.result] += 1
        if trial.result in ('P', 'A'):
            factual = trace[trial.choice-1].pay
            counts['tied_change'] += int(not min(factual.margin, h.d.best(trial.scores[-1])[1]))
        native = probes[start]
        if trial.result != 'P':
            check(native == (trial.result, trial.choice), 'stopping point')
            continue
        check(isinstance(native, h.Edit) and
              (old, stale, trial.states[-1], trial.scores[-1]) ==
              (native.ordinary, native.stale, native.state, native.scores), 'terminal replay')
        rec = original(circuit, tick, trace, native)
        records.append(rec)
        delay = rec.choice-1-rec.start
        if delay >= 6 and rec.lead and rec.gap and (rec.child or rec.shadow):
            cases[start] = trial
    return dict(counts), records, cases


def verify_representatives(rows):
    with (HERE.parent/'parents.csv').open() as stream:
        chosen = [r for r in csv.DictReader(stream)
                  if int(r['tick']) in h.TARGETS and int(r['uid']) == h.TARGETS[int(r['tick'])]]
    check(len(chosen) == 3, 'prior selected events')
    for row in chosen:
        eligible = [e for e in rows if e.tick == int(row['tick']) and e.lead and e.gap
                    and e.choice-e.start-1 >= 6 and e.fifth == int(row['fifth'])
                    and (e.child or e.shadow)]
        longest = min(eligible, key=lambda e: e.start)
        check(longest == h.E(*(int(row[k]) for k in h.E._fields)) and
              int(row['probes']) == len(eligible) and
              int(row['delay']) == longest.choice-longest.start-1, 'published comparison')
