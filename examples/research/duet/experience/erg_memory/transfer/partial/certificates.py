"""Check both sides of every bound with integer arithmetic only."""
from math import gcd
from pathlib import Path

from . import model as m

check = m.check
FILE = Path(__file__).with_name('proof.json')


def sparse(pairs, width, positive):
    check(type(pairs) is list, 'sparse vector')
    previous = -1
    for term in pairs:
        m.b.integers(term, 2)
        i, x = term
        check(previous < i < width and (x > 0 if positive else x != 0), 'invalid sparse term')
        previous = i
    return pairs


def validate_witness(witness, inputs):
    sparse(witness, 2*m.N, True)
    check(all(sum(row[j]*n for j, n in witness) == value
              for row, value in zip(m.ROWS, inputs, strict=True)), 'incompatible witness')


def endpoint(cert, tables, inputs, objective, direction):
    """Certify min(direction * objective) and compare to an integer table."""
    check(type(cert) is dict and set(cert) == {'scale', 'dual', 'table'}, 'certificate')
    scale, table = cert['scale'], cert['table']
    check(type(table) is int and 0 <= table < len(tables), 'table index')
    dual = sparse(cert['dual'], len(inputs), False)
    check(type(scale) is int and scale > 0 and gcd(scale, *(x for _, x in dual)) == 1,
          'invalid scale')
    # The same inequality must hold on every binary pattern in *both* blocks.
    terms = [(m.ROWS[i], weight) for i, weight in dual]
    check(all(sum(row[j]*weight for row, weight in terms) <= scale*direction*value
              for j, value in enumerate(objective)), 'invalid dual')
    bound = -((-sum(inputs[i]*w for i, w in dual)) // scale)
    attained = direction * sum(objective[j]*n for j, n in tables[table])
    check(bound == attained, 'bound not attained')
    return direction * bound


def verify(doc, inputs, new):
    check(type(doc) is dict and set(doc) == {'codes', 'inputs', 'exports', 'tables', 'proofs'},
          'certificate envelope')
    m.b.integers(doc['inputs'], len(m.ROWS))
    check(doc['codes'] == list(m.b.CODES) and doc['inputs'] == list(inputs),
          'different observations')
    check(doc['exports'] == [new[k][1]['export_sha256'] for k in m.ORDER], 'different exports')
    tables = doc['tables']
    check(type(tables) is list and tables, 'no witnesses')
    for table in tables:
        validate_witness(table, inputs)
    objectives = m.objectives(inputs)
    check(set(doc['proofs']) == set(objectives), 'objective list')
    result = {k: {} for k in m.SIDES}
    for key, objective in objectives.items():
        side, measure = key.split('.')
        certs = doc['proofs'][key]
        check(type(certs) is list and len(certs) == 2, 'endpoint pair')
        pair = [endpoint(c, tables, inputs, objective, d)
                for c, d in zip(certs, (1, -1), strict=True)]
        check(pair[0] <= pair[1], 'inverted bounds')
        result[side][measure] = pair
    return result
