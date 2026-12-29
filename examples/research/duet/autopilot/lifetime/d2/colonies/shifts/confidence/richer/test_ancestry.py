"""Small ancestry controls. Run ancestry.replay() for the full ledger check."""
import io
import unittest

from . import ancestry as t

CHILD = '41410147210712011215060016450732134371336045232526061044'
PARENT = '41410147210716011215060016450732134371336045232526061044'
BEFORE = '41410147212716011215060016450732134371336045232526061044'


class Ancestry(unittest.TestCase):
    def test_sites(self):
        self.assertEqual(t.flip(BEFORE, 31), PARENT)
        self.assertEqual(t.flip(PARENT, 41), CHILD)
        self.assertEqual(t.describe(PARENT, 41), dict(bit=41, state=0, cue=1,
                                                       field='rise', before=6, after=2))
        self.assertEqual(t.describe(BEFORE, 31), dict(bit=31, state=0, cue=0,
                                                      field='no_rise', before=2, after=0))
        with self.assertRaises(ValueError):
            t.flip('0'*56, 1)

    def test_background(self):
        # Last two successful changes, including 20 intervening clone births.
        versions = [dict(id=598349, tick=257904, code=BEFORE, edit=None),
                    dict(id=598916, tick=258153, code=PARENT, edit=t.describe(BEFORE,31)),
                    dict(id=608278, tick=262068, code=CHILD, edit=t.describe(PARENT,41))]
        result = t.background(versions)
        self.assertIsNone(t.background(versions, -1))
        self.assertEqual(result['full_after_toggle'], [598916])
        self.assertEqual(result['tick'], 262068)
        self.assertEqual([r['bits'] for r in result['panel']], [[],[31],[41],[31,41]])
        fixed = ['tolerate']*6
        ladder = ['switch']+fixed[1:]
        base, first, last, both = result['panel']
        for row in (base, first):
            self.assertEqual((row['unpadded'], row['padded']), (fixed, fixed))
        self.assertEqual((last['unpadded'], last['padded']), (ladder, fixed))
        self.assertIsNone(last['historical_id'])
        self.assertEqual((both['unpadded'], both['padded']), (ladder, ladder))

    def test_reversion_is_a_new_version(self):
        # A clone, a successful edit and a second successful edit restoring
        # the initial table. The first resident dies on the tick of birth.
        rows = (f'-1 0 1 -1 {PARENT}\n0 1 3 -1\n1 2 {t.END+1} 41\n'
                f'2 3 {t.END+1} 41\nL 2 {CHILD}\nL 3 {PARENT}\n')
        ledger = dict(start=1, born=3, edits=2, live=2, hist={CHILD:1, PARENT:1},
                      choices=2*t.END-2, draw=PARENT, rank=1)
        graph = t._read(io.StringIO(rows),ledger)
        self.assertEqual(list(graph[3]), [0,0,2,3])
        self.assertEqual(list(graph[6]), [0,0,2,0])
        path, changes = t._path(3,*graph[:-1])
        self.assertEqual([x[0] for x in path], [0,1,2,3])
        self.assertEqual([x['id'] for x in changes], [0,2,3])
        self.assertEqual([x['generation'] for x in changes], [0,2,3])
        with self.assertRaises(ValueError):
            t._read(io.StringIO(rows.replace('2 3 ', '0 3 ')), ledger)

    def test_screen_matches_all_legal_neighbors(self):
        for code in (t.a.witness(), CHILD, PARENT):
            for bit in range(168):
                try:
                    neighbor = t.flip(code, bit)
                except ValueError:
                    continue
                table = t.a.archive.machine(neighbor, True)
                expected = sum(1 << j for j,k in enumerate(t.a.SIGNS)
                               if t.a.gradient(table,k) == 31)
                self.assertEqual(t._full(neighbor), expected)


if __name__ == '__main__':
    unittest.main()
