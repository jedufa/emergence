"""Certify transmission outcomes for 10 jointly considered binary survival results.

Constraints are the size, 10 marginal and 45 pair survival counts. The
substitution results are used for interpretation, not added to the 56
equations. A witness is a feasible anonymous table, never an assignment.
"""
import json

from ..lineage.blocks import pilot
from . import evidence as e

blocks = pilot.v
b, t, check = blocks.b, blocks.t, blocks.check
HERE = e.d.HERE


def values(bits):
    z = dict(zip(b.CODES, bits, strict=True))
    ordinary, exchange, other = (sum(bits[i:j]) for i, j in ((0, 3), (3, 6), (6, 10)))
    unique = bool(exchange and not ordinary and not other)
    out = dict(ordinary_any=bool(ordinary), exchange_any=bool(exchange),
               ordinary_only=ordinary and not exchange, exchange_only=exchange and not ordinary,
               turnover=bool(exchange) != bool(ordinary),
               net=int(bool(exchange))-int(bool(ordinary)),
               exchange_exclusive=unique, exchange_single=unique and exchange == 1,
               ordinary_exclusive=ordinary and not exchange and not other,
               ordinary_single_ten=ordinary == 1 and not exchange and not other)
    legacy = b.measures(bits)
    for rule in 'BCF':
        out['single_X'+rule] = unique and exchange == 1 and z['X'+rule]
    for rule in 'CF':
        kept = all(z[s+rule] for s in ('', 'W', 'R'))
        out[rule+'_both'] = kept
        out[rule+'_all'] = kept and z['X'+rule]
        out['robust_'+rule] = legacy['robust_'+rule]
    out['robust_gap'] = out['robust_C'] - out['robust_F']
    return {key: int(n) for key, n in out.items()}


EVENTS = tuple(map(values, b.PATTERNS))
OBJECTIVES = {key: tuple(row[key] for row in EVENTS) for key in EVENTS[0]}


def certify(inputs):
    from ..lineage.certificates.search import certificate
    certificates, witnesses = {}, []
    for name, objective in OBJECTIVES.items():
        certificates[name] = pair = {}
        for key, sign in (('lower', 1), ('upper', -1)):
            pair[key] = certificate(inputs, objective, sign, witnesses)
            witnesses.append(pair[key]['witness'])
    return dict(codes=b.CODES, margins=inputs, certificates=certificates)


def verify(inputs, doc):
    check(set(doc) == {'codes', 'margins', 'certificates'}, 'unexpected envelope')
    b.validate(doc['margins'])
    check(doc['codes'] == list(b.CODES) and doc['margins'] == list(inputs),
          'different observations or code order')
    certs = doc['certificates']
    check(set(certs) == set(OBJECTIVES), 'missing objective')
    out = {}
    for key, obj in OBJECTIVES.items():
        pair = certs[key]
        check(set(pair) == {'lower', 'upper'}, 'endpoint naming')
        lo, first = b.endpoint(pair['lower'], inputs, obj, 1)
        hi, last = b.endpoint(pair['upper'], inputs, obj, -1)
        check(first <= last, 'witness order')
        out[key] = dict(bounds=[lo, hi], attained=[first, last])
    return out


def prove(c, name, record=False):
    inputs = b.observed(c)
    path = HERE/('proof_'+name+'.json')
    if record and not path.exists():
        doc = certify(inputs)
        raw = json.dumps(doc, sort_keys=True, separators=(',', ':'))+'\n'
        verify(inputs, json.loads(raw))
        with path.open('x') as out:
            out.write(raw)
    return verify(inputs, e.v.read(path))


def pilot_bounds(c):
    # This histogram is uniquely fixed by the inclusions in pilot.pilot.
    histogram = {0: 35, 210: 2, 251: 1}
    def total(row):
        return sum(row[i]*n for i, n in histogram.items())
    check(tuple(map(total, b.ROWS)) == b.observed(c), 'pilot counts')
    return {k: dict(bounds=[total(obj)]*2, attained=[total(obj)]*2)
            for k, obj in OBJECTIVES.items()}


def groups(old):
    initial = pilot.pilot(old)[0]
    p, q, r = (blocks.collect(old, n)[0] for n in (792, 2048, 8192))
    return {'0_38': initial, '38_792': p.net(initial), '792_2048': q.net(p),
            '2048_8192': r.net(q)}


def pool(rows):
    check(rows and all(set(row) == set(OBJECTIVES) for row in rows), 'incomplete pool')
    return {k: {field: [sum(r[k][field][i] for r in rows) for i in (0, 1)]
                for field in ('bounds', 'attained')} for k in OBJECTIVES}


def earlier(old, record=False):
    return {name: pilot_bounds(c) if name == '0_38' else prove(c, name, record)
            for name, c in groups(old).items()}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    rows = earlier(e.v.verify(), parser.parse_args().record)
    print(json.dumps(pool(list(rows.values())), sort_keys=True))
