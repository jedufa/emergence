"""Small public tests. The full clock comparison requires the two private records."""
from fractions import Fraction
import json
from pathlib import Path
import unittest

from . import siblings as s


def person(tick, label, kids, family=(1, 2), width=1, new_pair=True):
    counts = s.outcomes(tick, tick+300, list(range(tick+1, tick+kids+1)))
    return s.Birth(family, tick, width, (label,), bool(label), new_pair, 2, counts)


class Siblings(unittest.TestCase):
    def test_clock(self):
        t = s.CUTOFF
        values = s.outcomes(t, t+512, [t+128, t+129, t+256, t+257, t+511])
        self.assertEqual([values['children_'+str(k)] for k in s.HORIZONS], [1, 3, 5])
        self.assertEqual(s.outcomes(t, t+128, [])['alive_128'], 0)
        self.assertEqual(s.outcomes(t, t+129, [])['alive_128'], 1)
        self.assertEqual(s.outcomes(t, t+1, [])['parent_512'], 0)
        self.assertIsNone(s.outcomes(t+1, t+2, []))
        for end, children in [(t+513, []), (t+20, [t]), (t+20, [t+20])]:
            with self.assertRaises(ValueError):
                s.outcomes(t, end, children)

    def test_sparse_panel(self):
        self.assertEqual(s.response(('s', 's')), (0,)*96)
        # One positive receptor with one motor offset. All four inputs are positive.
        token = 's4334333333'
        self.assertEqual(s.response(('s', token)), (96, 0, 0, 0, 0, 0)*16)

    def test_weights_and_order(self):
        rows = [person(60001, 0, 2), person(60002, 1, 2), person(60003, 0, 0),
                person(60004, 0, 2, (2, 3)), person(60005, 2, 0, (2, 3)),
                person(60006, 2, 1, (2, 3)), person(60007, 3, 4, (5, 6))]
        result = s.comparison(rows, primary=True)
        self.assertEqual((result['new'], result['entry'], result['families']), (3, 3, 2))
        self.assertEqual(result['children_512']['difference'], '-2/3')
        self.assertEqual(result['equal_family'], '-1/4')
        self.assertFalse(result['prediction'])
        pairs = result['order']
        self.assertEqual(pairs['new_first']['weight'], '1/2')
        self.assertEqual(pairs['entry_first']['weighted_mean'], '-6/5')
        self.assertEqual(pairs['entry_first']['mean'], '-1')
        self.assertIsNone(pairs['same_tick']['mean'])

    def test_removal_across_widths_and_partial_groups(self):
        rows = [person(60001, 0, 2), person(60002, 1, 3), person(60003, 2, 5),
                person(60004, 0, 0, width=2), person(60005, 1, 1, width=2),
                person(60006, 0, 1, (3, 4)), person(60007, 2, 1, (3, 4))]
        groups = s.match(rows)
        self.assertEqual(len(groups), 3)
        self.assertEqual(len(s.match(rows, width=False)), 2)
        for family in (True, False):
            key = (lambda x: x.family) if family else (lambda x: x.signature)
            actual = s.omissions(groups, family)
            direct = []
            for token in {key(x) for x in rows if x.new}:
                kept = [x for x in rows if key(x) != token]
                direct.append(s.effect(s.match(kept)))
            self.assertEqual(actual['removed'], len(direct))
            self.assertEqual(actual['minimum'], str(min(direct)))
            self.assertEqual(actual['maximum'], str(max(direct)))
            self.assertEqual(actual['signs'], s.signs(direct))

    def test_no_coverage_and_tie(self):
        rows = [person(60001, 0, 0, new_pair=False), person(60002, 1, 0)]
        result = s.comparison(rows, primary=True)
        self.assertFalse(result['prediction'])
        self.assertEqual(result['omit_family']['empty'], 1)
        self.assertEqual(result['omit_response']['empty'], 1)
        missing = s.comparison([x for x in rows if x.new_pair], primary=True)
        self.assertEqual(missing['strata'], 0)
        self.assertIsNone(missing['prediction'])
        self.assertIsNone(missing['children_512'])

    def test_receipt(self):
        data = json.loads(Path(s.__file__).with_suffix('.json').read_bytes())
        self.assertEqual(s.w.digest((s.HERE/'SIBLINGS.md').read_bytes()), data['plan_sha256'])
        primary = data['primary']
        for k in ('births', 'entry', 'new', 'new_pair'):
            self.assertEqual(data['all_births'][k], data['late'][k]+primary['eligible'][k])
        for method in ('primary', 'any_width', 'both_pairs_new'):
            group = data[method]
            effects = group['children_512']
            self.assertEqual(group['strata'], sum(effects['strata'].values()))
            pairs = [p for p in group['order'].values() if p['pairs']]
            total = sum(Fraction(p['weight'])*Fraction(p['weighted_mean']) for p in pairs)
            self.assertEqual(total/group['new'], Fraction(effects['difference']))
            self.assertEqual(sum(Fraction(p['weight']) for p in pairs), group['new'])
        self.assertEqual(primary['children_512']['difference'], '-4927/189945')
        self.assertEqual(primary['parent_512']['new']['total'],
                         primary['new']-primary['children_512']['new']['zero'])
        self.assertEqual(primary['parent_512']['entry']['total'],
                         primary['entry']-primary['children_512']['entry']['zero'])
