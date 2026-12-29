"""Reselect by net energy, check the frozen choices and replay other laws."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from . import model as m

HERE = Path(__file__).parent


def rounded(n):
    return round(float(n), 9)


def law(tables, code, length, f, d):
    methods = {**tables, 'counter2': m.counter(2), 'counter3': m.counter(3),
               'collapse2': m.collapse(tables['k2']), 'collapse3': m.collapse(tables['k3'])}
    binary = m.evaluate(m.binary(code), length, d, f)
    totals = {'binary': binary}
    for name, table in methods.items():
        result = m.evaluate(m.signed(table), length, d, f)
        if result[0] != Fraction(*m.signed_total(table, length, d, f)):
            raise ValueError('independent forward playback disagrees')
        totals[name] = result
    expected = {}
    for name, (net, correct, early) in totals.items():
        expected[name] = dict(net=rounded(net), accuracy=rounded(sum(correct) / 3),
                              phases=list(map(rounded, correct)),
                              first_after_switch=list(map(rounded, early[1:])),
                              surplus_per_offer=rounded((net - binary[0]) / (3 * length)))
    return expected


def report(tables, selection):
    score = {k: Fraction(v['exact']) for k, v in selection.items()}
    tests = dict(beats_binary=score['k2'] > score['binary'],
                 diminishing_gain=score['k3'] - score['k2'] < score['k2'] - score['k1'])
    return dict(training=selection, predictions=tests,
                tests={f'{n}x3': {str(Fraction(f, d)): law(tables, selection['binary']['code'], n, f, d)
                                  for f, d in ((0, 1), (1, 16), (1, 8), (1, 4), (1, 2))}
                       for n in (8, 16, 20, 32, 64)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true', help='write the new report after frozen checks')
    args = parser.parse_args()
    tables, selection = m.select()
    if tables != json.loads((HERE / 'selected.json').read_text()):
        raise ValueError('selection drift')
    counts = report(tables, selection)
    path = HERE / 'results.json'
    if args.record:
        path.write_text(json.dumps(counts, indent=2) + '\n')
    if counts != json.loads(path.read_text()):
        raise ValueError('training or transfer drift')
    print(counts['predictions'])
    for key, row in counts['tests']['32x3']['1/8'].items():
        print(key, row['net'], row['first_after_switch'])


if __name__ == '__main__':
    main()
