"""Count partial omissions without exporting individual events or reading values."""
from . import edits, history as h
from .native import check


def opportunities(uid, trace):
    charge_actor, = [u for u in h.BORN if list(h.TARGETS.values()).count(u) == 1]
    for start in range(2, len(trace)):
        old = trace[start-1].pay
        gain = old.balance-trace[start-2].pay.balance
        if uid == charge_actor:
            if old.parent and old.ready == trace[start-2].pay.balance and gain == -15:
                yield start, 15
        elif old.act == 5 and old.intake == 6 and not old.parent and gain == 5:
            yield start, -5


def evaluate(circuit, trace, probes, cases, counts):
    tested = set()
    for start, span in opportunities(circuit.uid, trace):
        old = trace[start-1].pay
        delay = len(trace)-1-start
        key = 'short' if delay < 6 else 'selected' if start in cases else 'other'
        counts[key+'_opportunities'] += 1
        tested.add(start)
        targets = []
        for omitted in range(abs(span)+1):
            value = old.balance+omitted*(1 if span > 0 else -1)
            trial = edits.first(circuit, trace, start, value)
            counts['amount_tests'] += 1
            counts[dict(A='earlier', C='unchanged', M='merged', P='target')[trial.result]] += 1
            if omitted == 0:
                check((trial.result, trial.choice) == ('M', start+1), 'nonidentity sham')
            if omitted == abs(span):
                native = probes[start]
                endpoint = ('P', len(trace)) if isinstance(native, h.Edit) else native
                check(endpoint == (trial.result, trial.choice), 'stale endpoint disagreement')
            original = trace[trial.choice-1].pay
            other, lead = original.act, original.margin
            if trial.result != 'M':
                other, lead = h.d.best(trial.scores[-1])
            if trial.result == 'P':
                targets.append(omitted)
                check((original.act, other) in ((0, 5), (5, 0)), 'new terminal action')
            if not min(original.margin, lead) and original.act != other:
                counts['tied_changes'] += 1
        counts[key+'_responses'] += int(bool(targets))
        if key == 'selected':
            threshold = 14 if span > 0 else 3 if trace[-1].pay.parent else 5
            counts['thresholds_met'] += int(targets == list(range(threshold, abs(span)+1)))
    check(tested.issuperset(cases), 'missing selected payment')
