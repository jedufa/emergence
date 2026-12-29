"""Recompute both energy laws, reachability and finite first-hit probabilities."""
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path

from ..confidence import model
from . import graph as g

HERE = Path(__file__).parent
PLAN = '172def1c5f23e2ea325dfd27fe735d5a86c360775ce035ed72ecfc9b7afce0a2'
PRICES = ('free', 'reachable', 'duplication')


def energies(length):
    scores = {}
    for table in g.TABLES:
        value = Fraction(*model.signed_total(table, length))
        if value != model.evaluate(model.signed(table), length)[0]:
            raise ValueError('inconsistent conditional returns')
        scores[table] = value
    parent = model.evaluate(model.signed(g.SOURCE[:2]), length)[0]
    if parent != scores[g.SOURCE]:
        raise ValueError('duplication changed parent')
    return scores


def priced(raw, length, price):
    amount = Fraction(3*length, 96)
    return {x:v-amount if price == 'duplication' or
            (price == 'reachable' and any(abs(a) == 2 for a in x[:2])) else v for x,v in raw.items()}


def compact(value):
    """Retain exact arithmetic through comparisons. Round only displayed energy."""
    return round(float(value), 9)


def mutation_summary(scores, neighbors):
    start = scores[g.SOURCE]
    return dict(better=[dict(table=x, energy=compact(scores[x])) for x in neighbors if scores[x] > start],
                equal=sum(scores[x] == start for x in neighbors),
                worse=sum(scores[x] < start for x in neighbors))


def condition(length, price, raw, writer, digest):
    scores = priced(raw, length, price)
    start, parent, target = scores[g.SOURCE], raw[g.SOURCE], scores[g.TARGET]
    peak = max(scores.values())
    optima = {x for x in scores if scores[x] == peak}
    improved = {x for x in scores if scores[x] > parent}
    routes = {}
    for kind, q in [('strict', 0), ('allow_ties', 8)]:
        path = g.route(scores, q)
        path['best'] = compact(path['best'])
        routes[kind] = path
    for q in (0, 1, 8):
        graph = g.accepts(scores, q)
        accept = Fraction(q,8) if start == parent else Fraction(int(start > parent))
        curves = [g.first_hits(graph, goals) for goals in ({g.TARGET}, optima, improved)]
        for n in g.HORIZONS:
            hits = [curve[n] for curve in curves]
            digest.update(('|'.join(map(str, (length, price, q, n, accept, *hits)))+'\n').encode())
            writer.writerow([length, price, str(Fraction(q,8)), n, str(accept),
                             *(f'{float(v):.12g}' for v in hits + [p*accept for p in hits])])
    singles = g.NEIGHBORS[g.SOURCE]
    return dict(start=compact(start), target=compact(target), optimum=compact(peak),
                optima=len(optima), confidence_optimal=g.TARGET in optima,
                one_step=mutation_summary(scores, singles),
                neutral_first_edits=[x for x in singles if scores[x] == start],
                two_entry=mutation_summary(scores, g.DOUBLE), paths=routes)


def render():
    if sha256((HERE/'PLAN.md').read_bytes()).hexdigest() != PLAN:
        raise ValueError('registration drift')
    prior = Path(model.__file__).parent
    selected = json.loads((prior/'selected.json').read_text())
    if tuple(selected['k1'])*2 != g.SOURCE or tuple(selected['k2']) != g.TARGET:
        raise ValueError('changed starting rule or target')
    prior_scores = json.loads((prior/'results.json').read_text())['training']
    results, digest = {}, sha256()
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['phase_length','price','neutral_acceptance','proposals','accept_duplicate',
                     'target','optimum','above_parent','initial_target','initial_optimum','initial_above_parent'])
    for length in (32, 20):
        raw = energies(length)
        if length == 32:
            if (max(raw.values()) != raw[g.TARGET] or raw[g.TARGET] != Fraction(prior_scores['k2']['exact'])
                    or raw[g.SOURCE] != Fraction(prior_scores['k1']['exact'])):
                raise ValueError('training law drift')
        results[length] = dict(parent=compact(raw[g.SOURCE]), **{
            price: condition(length, price, raw, writer, digest) for price in PRICES})
    body = dict(post_selection=True, plan_sha256=PLAN, probabilities_sha256=digest.hexdigest(),
                phase_lengths=results)
    return {'results.json':(json.dumps(body,sort_keys=True,indent=2)+'\n').encode(),
            'probabilities.csv':stream.getvalue().encode()}


if __name__ == '__main__':
    for name, body in render().items():
        if body != (HERE/name).read_bytes():
            raise ValueError('accessibility result drift')
    print('All duplicate-table comparisons matched.')
