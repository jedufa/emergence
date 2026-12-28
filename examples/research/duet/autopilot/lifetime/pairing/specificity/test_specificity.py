from collections import Counter, defaultdict
import csv
import json
import unittest

from . import run
from .replay import Birth


class Specificity(unittest.TestCase):
    def test_birth_exclusions_and_ordered_widths(self):
        births = {
            10: Birth(10, 1, 2, 0, 0),   # focal
            11: Birth(11, 1, 3, 0, 1),   # same parent A
            12: Birth(12, 4, 2, 1, 0),   # same parent B
            13: Birth(13, 5, 10, 1, 0),  # focal member as parent
            14: Birth(14, 3, 6, 1, 0),   # matches
            15: Birth(15, 3, 6, 1, 0),   # repeated pair, different age
            16: Birth(16, 7, 8, 0, 0),   # same band and widths
            17: Birth(17, 7, 9, 0, 0),   # parent widths reversed
            18: Birth(18, 8, 9, 0, 0),   # next band
            19: Birth(19, 3, 4, 1, 1),   # no endpoint record
        }
        m = {i: dict(age=64, width_a=2, width_b=1, width=2) for i in range(10, 19)}
        m[15]['age'] = 1
        m[17].update(width_a=1, width_b=2)
        m[18]['age'] = 65
        self.assertEqual(run.controls(10, m, births, [False, True]),
                         dict(band=[3, 2], exact=[2, 1], endpoint=[5, 2], all=[6, 3]))

    def test_members_have_equal_weight(self):
        rows = [dict(actual=1, band_n=0, band_hits=0), dict(actual=0, band_n=1, band_hits=1),
                dict(actual=1, band_n=50, band_hits=0)]
        result = run.summary(rows, 'band')
        self.assertEqual((result['covered'], result['controls']), (2, 51))
        self.assertEqual(result['control_fraction'], 0.5)
        self.assertEqual(result['difference'], 0)
        self.assertEqual((result['lower'], result['upper']), (0, 0.3333333))
        self.assertIsNone(run.summary(rows[:1], 'band')['difference'])
        with self.assertRaises(ValueError):
            run.verify(record=True)

    def test_archived_recount(self):
        result = run.verify()
        self.assertEqual((result['actual'], result['comparisons']), (426, 485*718))
        panels = result['panels']
        coverage = [panels[a]['covered'] for a in ('exact', 'band', 'endpoint', 'all')]
        self.assertEqual(coverage, sorted(coverage))
        self.assertEqual(coverage, [212, 451, 485, 485])
        self.assertEqual(panels['band']['actual'], 401)
        self.assertEqual(result['pair_diff_split']['1']['band']['actual'], 25)

    def test_control_recount_by_incidence(self):
        # Independent broad counts from frequencies minus ineligible births.
        # Compare matched strata by explicit set intersections.
        data = json.loads(run.p.choices.SOURCE.read_bytes())
        genes = {uid: (a, b) for uid, a, b in data['entry']}
        parents = {}
        related = defaultdict(set)
        for uid, two in enumerate(data['donors'], data['first_child']):
            genes[uid] = tuple(genes[code >> 1][code & 1] for code in two)
            parents[uid] = tuple(code >> 1 for code in two)
            for x in parents[uid]:
                related[x].add(uid)
        keys = sorted({tuple(sorted(genes[uid])) for uid in related})
        index = {k: i for i, k in enumerate(keys)}
        labels = {uid: tuple(index[tuple(sorted(genes[x]))] for x in pair)
                  for uid, pair in parents.items()}
        frequencies = Counter(labels.values())

        def read(name):
            return csv.DictReader((run.HERE/name).read_text().splitlines())

        cases = {int(r['uid']): {k: int(v) for k, v in r.items()} for r in read('members.csv')}
        masks = {int(r['uid']): int.from_bytes(bytes.fromhex(r['bits']), 'little')
                 for r in read('matches.csv')}
        groups, same_age = defaultdict(set), defaultdict(set)
        for uid, r in cases.items():
            bucket = ((r['age']-1)//64, *(max(map(len, genes[x])) for x in (*parents[uid], uid)))
            groups[bucket].add(uid)
            same_age[r['age']].add(uid)
        for members in groups.values():
            for uid in members:
                row, mask = cases[uid], masks[uid]
                hits = {i for i in range(len(keys)) if mask & (1 << i)}
                removed = set().union(*(related.get(x, ()) for x in (*parents[uid], uid)))

                def total(uids):
                    return sum(i in hits or j in hits for i, j in map(labels.get, uids))

                all_hits = sum(n for (i, j), n in frequencies.items() if i in hits or j in hits)
                self.assertEqual(row['all_n'], len(parents)-len(removed))
                self.assertEqual(row['all_hits'], all_hits-total(removed))
                for name, pool in [('endpoint', set(cases)), ('band', members),
                                   ('exact', members & same_age[row['age']])]:
                    candidates = pool-removed
                    self.assertEqual((row[name+'_n'], row[name+'_hits']),
                                     (len(candidates), total(candidates)))
