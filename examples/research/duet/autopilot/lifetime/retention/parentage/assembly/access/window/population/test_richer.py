"""Small cold-start exposure, expression, history and grouping checks."""
import json
from types import SimpleNamespace
import unittest

from . import richer as r


def one(drive, feedback, shift=0):
    row = [drive, 0, *([shift]*7), feedback]
    row[7] += 1
    return 's'+''.join(str(v+3) for v in row)


class RicherTests(unittest.TestCase):
    def test_padding_and_expression(self):
        x = r.coefficients(('s', one(1, -1)))
        y = r.coefficients((one(2, -2, 1), 's'+'3'*22))
        self.assertEqual(x, y)
        self.assertEqual(x[0], (1, (-1,), (0, 0, 0, 0, 96, 0)))
        self.assertEqual(r.extend(x, (0,)*6, 12), (12, 0, 0, 0, 0, 0))

    def test_binary_order_and_fourth_layer(self):
        pair = ('s', one(1, -1))
        layers = r.panel(r.coefficients(pair))
        self.assertEqual(sum(map(len, layers)), 510)
        self.assertEqual([x[4] for x in layers[1]], [0, 96, -96, 0])
        self.assertEqual(tuple(v for row in layers[3] for v in row),
                         r.history.analysis.signature(*pair, 96))

    def test_simultaneous_arrivals_and_full_prior(self):
        t = r.history.START
        record = SimpleNamespace(types={1:'A', 2:'B', 3:'C', 4:'C', 5:'D', 6:'B'},
                                 intervals={1:(t,t+3), 2:(t+1,t+3), 3:(t+4,t+5),
                                            4:(t+4,t+5), 5:(t+4,t+5), 6:(t+7,t+9)})
        spans = {0:[(t,t+3), (t+4,t+5), (t+7,t+9)]}
        events = list(r.arrivals(record, spans, {0:range(1, 7)}))
        self.assertEqual(events[0][2:], ({'C', 'D'}, {'A', 'B'}, 3))
        self.assertEqual(events[1][2:], ({'B'}, {'A', 'B', 'C', 'D'}, 1))

    def test_mixed_and_last_exclusion(self):
        probes = {'A': ('a', (1, 2)), 'B': ('b', (3, 2)), 'C': ('c', (1, 2)),
                  'D': ('d', (1, 4))}
        out = r.bucket()
        r.classify({'C', 'D'}, {'A', 'B'}, probes.get, out)
        self.assertEqual(out['event_counts']['panel_given_new']['mixed'], 1)
        self.assertEqual(out['last_match_excluded_for_new'], {'2':1})
        self.assertEqual(out['best_match']['panel_only'], 1)
        self.assertEqual(out['first_difference_for_new'], {'1':2, '2':1})

    def test_aggregate_identities(self):
        report = json.loads((r.HERE/'richer.json').read_bytes())
        groups = report['groups']
        all_returns = groups['all']
        for field in ('events', 'newborns', 'distinct_pair_arrivals'):
            self.assertEqual(all_returns[field], sum(groups[g][field] for g in
                             ('present_at_entry', 'absent_at_entry')))
        self.assertEqual(sum(all_returns['best_match'].values()), 590)
        self.assertEqual(sum(all_returns['comparisons'].values()), 706)
        self.assertEqual(all_returns['best_match']['panel_only'], 9)
        self.assertEqual(all_returns['event_counts']['panel_given_new'], dict(all=42, mixed=0, none=0))


if __name__ == '__main__':
    unittest.main()
