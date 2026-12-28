"""Small two-parent counterexamples and checks of the public CPU tables."""
import csv
from hashlib import sha256
import json
import unittest

from . import run
from .pedigree import EDGES, PARENTS, Graph, edge, quartiles, summarize


def graph(rows, pairs):
    parents = b''.join(PARENTS.pack(tick, i, 257+i, a, b) for i, (tick, a, b) in enumerate(rows))
    return Graph(parents, b''.join(EDGES.pack(*p) for p in pairs), [rows[-1][0]])


class GraphTests(unittest.TestCase):
    def test_depths_and_frozen_child(self):
        # Founder 1 reaches UID 259 through both parents. Count the founder once.
        # At 261, parent 257 wins the shortest tie but 260 has the longest chain.
        g = graph([(1, 1, 2), (1, 1, 3), (2, 257, 258), (3, 4, 259), (57601, 257, 260)],
                  [(0, 1, 0, 3, 1, 2, 2, 1),
                   (1, 1, 1, 0, 0, 0, 0, 0),
                   (2, 2, 1, 0, 1, 1, 0, 2),
                   (0, 0, 0, 2, 2, 1, 1, 1),
                   (2, 2, 0, 0, 1, 1, 0, 0)])
        self.assertEqual((g.short[261], g.long[261]), (2, 4))
        self.assertEqual(g.roots[259].bit_count(), 3)
        self.assertEqual(g.roots[261].bit_count(), 4)
        root, short = g.trace(261, 'short')
        self.assertEqual((root, short.transmissions, short.mutation_enabled), (1, 2, 1))
        self.assertEqual((short.point_targets, short.donor_loci, short.native_hits), (0, 22, 3))
        root, long = g.trace(261, 'long')
        self.assertEqual((root, long.transmissions, long.mutation_enabled), (1, 4, 3))
        self.assertEqual((long.point_targets, long.point_changes, long.deletions), (44, 2, 1))
        self.assertEqual(g.totals[57601].eligible_duplications, 1)
        self.assertEqual(g.totals[57601].native_targets, 8*128)
        sample = ('last', 57601, [(261, 2, 4)], 5, 1, 9, 5, 2)
        world, members = g.census(1, sample)
        self.assertEqual(world['founders_represented'], 4)
        self.assertEqual(world['members_per_founder_p50'], 0)
        self.assertEqual(len(members), 2)
        with self.assertRaisesRegex(ValueError, 'depth mismatch'):
            g.census(1, (*sample[:2], [(261, 2, 3)], *sample[3:]))

    def test_corrupt_or_noncausal_transcript(self):
        with self.assertRaisesRegex(ValueError, 'noncausal'):
            graph([(1, 1, 2), (1, 3, 257)], [(0,)*8]*2)
        with self.assertRaisesRegex(ValueError, 'lengths'):
            graph([(1, 1, 2)], [])
        with self.assertRaisesRegex(ValueError, 'freeze'):
            edge((1, 1, 0, 1, 0, 0, 0, 0), 0, False)
        with self.assertRaisesRegex(ValueError, 'strand'):
            edge((0, 0, 1, 0, 0, 0, 0, 0), 0, True)

    def test_nearest_ranks(self):
        self.assertEqual(list(quartiles([4, 10, 5, 2]).values()), [2, 2, 4, 5, 10])
        self.assertIsNone(quartiles([])['p50'])


def table(name):
    with (run.HERE/name).open() as f:
        return [{k: (None if v == '' else int(v) if v.isdigit() else v) for k, v in row.items()}
                for row in csv.DictReader(f)]


class ReceiptTests(unittest.TestCase):
    def test_archived_worlds_and_sample_schedule(self):
        data = json.loads((run.HERE/'results.json').read_text())
        self.assertEqual(data['d5_sha256'], sha256(run.d5.RESULT.read_bytes()).hexdigest())
        self.assertEqual(data['panel_sha256'], sha256(run.d5.PANEL.read_bytes()).hexdigest())
        self.assertNotEqual(data['sources']['main'], data['sources']['alt'])
        for name, digest in data['tables'].items():
            self.assertEqual(sha256((run.HERE/name).read_bytes()).hexdigest(), digest)
        worlds = table('worlds.csv')
        self.assertEqual(data['samples'], summarize(worlds))
        self.assertEqual(data['samples']['final_live']['worlds'], 17)
        self.assertEqual(data['samples']['last']['worlds'], 16)
        self.assertEqual([(r['uid'], r['depth']) for r in data['example']],
                         [(162787, 188), (162787, 712)])
        for old in run.d5.assignments():
            rows = [r for r in worlds if r['seed'] == int(old['seed'])]
            self.assertEqual([(r['cohort'], r['tick']) for r in rows], run.schedule(old))
            end = rows[-1]
            self.assertEqual(end['births'], int(old['births'])+int(old['normal_births']))
            self.assertEqual(end['mutation_enabled'], 2*int(old['births']))
            for key, source in [('point_changes', 'points'), ('additions', 'growths'),
                                ('eligible_duplications', 'eligible'), ('live', 'normal_active')]:
                self.assertEqual(end[key], int(old[source]))
            for r in rows:
                self.assertEqual(r['transmissions'], 2*r['births'])
                self.assertEqual(r['native_targets'], 128*r['mutation_enabled'])
                self.assertEqual(r['short_p50'] is None, r['live'] == 0)
                if r['live']:
                    self.assertLessEqual(r['short_p50'], r['long_p50'])
                    self.assertLessEqual(r['founders_per_member_max'], r['founders_represented'])

    def test_founder_reach_and_frozen_interval(self):
        rows = table('worlds.csv')
        entries = [r for r in rows if r['cohort'] == 'entry']
        self.assertEqual(len(entries), 16)
        reach = [r['founders_represented'] for r in entries]
        self.assertEqual((min(reach), max(reach)), (2, 12))
        for r in entries:
            self.assertEqual(r['live'], 512)
            self.assertEqual(r['founders_per_member_min'], r['founders_represented'])
        before, = [r for r in entries if r['seed'] == 2937091394]
        after, = [r for r in rows if r['cohort'] == 'endpoint']
        self.assertEqual(after['births']-before['births'], 43746)
        for key in ('point_changes', 'point_targets', 'native_hits', 'mutation_enabled'):
            self.assertEqual(before[key], after[key])
        self.assertEqual([r['live'] for r in rows if r['cohort'] == 'last'], [1]*16)

    def test_path_exposure_and_clock(self):
        paths = table('paths.csv')
        live = [r for r in table('worlds.csv') if r['live']]
        self.assertEqual(len(paths), 2*len(live))
        for row in paths:
            self.assertEqual(row['ages']+row['ticks_to_birth'], row['live']*row['tick'])
            self.assertEqual(row['births'], row['transmissions'])
            self.assertLessEqual(row['mutation_enabled'], row['transmissions'])
            self.assertLessEqual(row['point_changes'], row['point_targets'])
            self.assertLessEqual(row['point_targets'], row['donor_loci'])
            self.assertLessEqual(row['native_hits'], row['native_targets'])


if __name__ == '__main__':
    unittest.main()
