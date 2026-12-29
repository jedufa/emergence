"""Recompute exact counterfactuals and compare the integer receipts."""
import json
from . import masks as m


def margins(results):
    def delta(k, rule):
        row = results[k][rule]
        return row['net'] / row['den']
    return {k: delta(k, 'k2') - delta(k, 'k1') for k in results}


if __name__ == '__main__':
    data = m.report()
    m.check(data == json.loads((m.HERE / 'results.json').read_text()), 'expectations differ')
    print(margins(data))
