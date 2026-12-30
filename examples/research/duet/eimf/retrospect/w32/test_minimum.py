"""Small positive and adversarial examples for the third W32 pass."""
from pathlib import Path
import shutil
from struct import Struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ...records import encode, seal
from . import discover, minimum as m, reduction as r


def small(width=2):
    # All rows negate at each reading. In the first panel the third sign is
    # determined by the first. The second panel reaches all eight sign tuples.
    links = [[0, -1], [0, 0, -1], [0, 0, 0, -1]]
    votes = [[v] + [0]*6 for v in (1, 4-width, 1)]
    if width == 2:
        starts = [(1, 2, 3), (1, -2, 3), (-1, 2, -3), (-1, -2, -3)]
        paths = [['1', '3', '0'], ['2', '3', '0']]
    else:
        starts = [(1, 2, 3), (1, -2, -3), (-1, 2, -3), (-1, -2, 3)]
        paths = [['0', str(i), '0'] for i in (1, 2, 3)]
    case = links, votes, [0]*7, starts, [(v, v) for v in (24, 40, 56, 72)]
    model = r.reduce_controller(*case)
    model.update(coordinate_lower=r.verify_witnesses(case, model, paths), witnesses=paths)
    return case, model


class ProofTests(unittest.TestCase):
    def test_sign_lift_requires_every_pair(self):
        points = {(-2, 5), (0, 4), (5, 6), (7, 8)}
        term = m._sign_rule(0, points)
        self.assertEqual([m._lift_value(term, [x]) for x in (-2, 0, 5, 7)], [5, 4, 6, 8])
        self.assertIsNone(m._sign_rule(0, points | {(5, 7)}))
        self.assertIsNone(m._sign_rule(0, points | {(8, 13)}))

    def test_interval_replay_must_cover_starts_and_fix_winners(self):
        case, model = small()
        rows = r._enclosure(case[0], case[3])[0]
        table = {h[:2]: (h[2], h[2]) for h in case[3]}
        rule = m.Rule(case, model, 'interval', (0, 1), table, (0, 1), 2)
        m._check_interval(rule, rows)
        m._check_examples(rule)
        table[1, -2] = (-3, 3)
        with self.assertRaisesRegex(ValueError, 'ambiguous winner'):
            m._check_interval(rule, rows)
        del table[1, -2]
        with self.assertRaisesRegex(ValueError, 'start'):
            m._check_interval(rule, rows)

    def test_partial_context_must_close_under_parents_and_all_prices(self):
        case, _ = small()
        case[0][2] = [0, -1, 0, 0]
        model = r.reduce_controller(*case)
        rows = r._enclosure(case[0], case[3])[0]
        table = {(-1,): (-3, -1), (1,): (1, 3)}
        rule = m.Rule(case, model, 'interval', (0, 1), table, (0,), 2)
        rule.first = m._check_interval(rule, rows)
        m._check_examples(rule)
        table[-1,] = (-3, -3)
        with self.assertRaisesRegex(ValueError, 'not closed'):
            m._check_interval(rule, rows)
        rows[2][3] = 1
        with self.assertRaisesRegex(ValueError, 'omits a parent'):
            m._check_interval(rule, rows)
        rows[0][4] = 1
        with self.assertRaisesRegex(ValueError, 'feeds a retained'):
            m._check_interval(rule, rows)

    def test_resigned_catalog_and_receipt(self):
        with TemporaryDirectory() as name:
            path = Path(name) / 'record'
            path.write_bytes(encode(seal('retrospect.w32', {'catalog': {}})))
            with self.assertRaisesRegex(ValueError, 'reviewed'):
                m.build(path)
            path.write_bytes(encode(seal('retrospect.minimum', {'minimum': True})))
            with patch.object(m, 'build', return_value={'minimum': 1}):
                with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                    m.verify(None, path)


@unittest.skipUnless(shutil.which('g++'), 'C++20 compiler required')
class NativeProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.exe = discover.compile_helper(Path(temp.name), 'minimum')

    def test_exact_quotient_and_forged_action(self):
        case, model = small()
        rule, proof = m._solve(case, model, self.exe, cap=4)
        self.assertEqual((proof['minimum'], proof['keys']), (2, 4))
        self.assertIsNotNone(rule.first)
        m._audit_decoder(rule)
        rule.first[0] = [1023, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'compact decoder mismatch'):
            m._audit_decoder(rule)
        rule.first = None
        m._check_examples(rule)
        file = self.exe.parent / 'lookup'
        blob = bytearray(file.read_bytes())
        blob[4] = 6  # Replace a legal digit by another one.
        file.write_bytes(blob)
        self.assertIsNone(m._shortcut(rule, self.exe, r._enclosure(case[0], case[3])[0]))
        rule.table = m._read_table(file, 4, 2, m.PAIR)
        with self.assertRaisesRegex(ValueError, 'decoder mismatch'):
            m._check_examples(rule)
        with self.assertRaisesRegex(ValueError, 'length'):
            m._read_table(file, 3, 2, m.PAIR)
        file.write_bytes(blob[:m.PAIR.size]*4)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            m._read_table(file, 4, 2, m.PAIR)

    def test_three_requires_pair_exclusions(self):
        case, model = small(3)
        _, info = m._solve(case, model, self.exe, cap=8)
        self.assertEqual((info['minimum'], info['method']), (3, 'rank'))
        paths = info['witnesses']
        self.assertEqual(r.verify_witnesses(case, model, paths), 3)
        self.assertLess(r.verify_witnesses(case, model, paths[:-1]), 3)
        paths[0][0] = paths[0][1]
        with self.assertRaisesRegex(ValueError, 'distinguishing word'):
            r.verify_witnesses(case, model, paths)

    def test_cap_or_extrema_never_certifies_an_upper_bound(self):
        case, model = small()
        with self.assertRaisesRegex(ValueError, 'minimum unresolved'):
            m._solve(case, model, self.exe, cap=1)
        result, table = m._run(self.exe, 'extrema', case, 8, (3, 2))
        self.assertFalse(result['complete'])
        self.assertNotIn('coordinates', result)
        self.assertEqual(table.stat().st_size, 0)

    def test_closed_interval_matches_cpp(self):
        case, model = small()
        rules = r._enclosure(case[0], case[3])[0]
        extra = [7, 3, 2, list(rules.values()), 3, [0, 1, 2]]
        result, file = m._run(self.exe, 'interval', case, 4, extra, model['formula']['decision'])
        table = m._read_table(file, result['keys'], 2, Struct('<4h'))
        self.assertEqual(table, {h[:2]: (h[2], h[2]) for h in case[3]})
        limited, _ = m._run(self.exe, 'interval', case, 1, extra, model['formula']['decision'])
        self.assertIsNone(limited)
