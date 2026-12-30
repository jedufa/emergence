"""Assignment, causal controls, precise replay and analysis denominators."""
import shutil
import subprocess
import unittest
from unittest.mock import patch

from ..d2.machine import canonical, compare
from ..d2.replay import replay as historical
from . import build, displacement, source, transplant
from .divergence import one_edit
from .analysis import _estimate, _primary, summarize


class Design(unittest.TestCase):
    def test_disjoint_assignments_cover_archive(self):
        donors = [d for block in source.PANELS.values() for d in block]
        origins = donors + [source.recipient(d) for d in donors]
        self.assertEqual(len(origins), 1536)
        self.assertEqual(set(origins), set(source.pins()))
        for invalid in [True, 7000511, 6000512, 7001024]:
            with self.assertRaises(ValueError):
                build(donor=invalid)
        with self.assertRaises(ValueError):
            build(panel='primary', donor=7000512)
        with self.assertRaises(ValueError):
            build(workers=3)

    def test_unknown_does_not_count_as_loss(self):
        with patch.dict(source.INPUTS, {'PLAN.md': '0'*64}):
            result = build()
        self.assertEqual(result['status'], 'UNKNOWN')
        self.assertNotIn('gains', result)
        with patch.dict(source.TRANSPLANT_INPUTS, {'TRANSPLANT.md': '0'*64}):
            result = transplant.build()
        self.assertEqual(result['status'], 'UNKNOWN')
        self.assertNotIn('fresh', result)

    def test_displacement_controls_and_absorbing_loss(self):
        with patch.dict(displacement.DISPLACEMENT_INPUTS, {'DISPLACEMENT.md': '0'*64}):
            result = displacement.build()
        self.assertEqual(result['status'], 'UNKNOWN')
        with self.assertRaisesRegex(ValueError, 'after loss'):
            displacement._outcomes([0, 0, 0, 1, 0, 0], False, True)
        with self.assertRaisesRegex(ValueError, 'after loss'):
            displacement._outcomes([1, 0, 0, 1, 1, 0], True, True)

    def test_action_equivalence_can_fail_two_mutations_later(self):
        a, b = [item[4] for item in transplant.EXPECTED]
        self.assertEqual(canonical(a), canonical(b))
        audit = one_edit(a, b)
        self.assertEqual(audit['rejected'], [0, 5, 6, 11])
        self.assertEqual(audit['equivalent'], 56)
        self.assertEqual(audit['different'], [])
        sites = [bit for bit in range(60) if (a ^ b) >> bit & 1]
        self.assertEqual(len(sites), 9)
        self.assertTrue(all(bit >= 12 and bit % 4 >= 2 for bit in sites))
        offers = {(bit-12)//4 for bit in sites if (bit-12)//4 % 3 != 1}
        self.assertEqual(offers, {0, 5, 6})
        self.assertTrue(offers.issubset(audit['rejected']))
        self.assertTrue(all(not (a >> j & 1) for j in offers))
        a, b = a ^ 8, b ^ 8
        self.assertEqual(canonical(a), canonical(b))
        a, b = a ^ 32, b ^ 32
        self.assertEqual(compare(a, b, 'block')['verdict'], 'DIFFERENT')

    def test_no_gain_and_missing_time_are_not_zero_effects(self):
        result = summarize([dict(gain=None, donor=7000514, recipient=7000002)], None, False)
        self.assertEqual(result['no_gain'], 1)
        self.assertIsNone(result['primary']['mean'])
        yes, no = [1, 1, 1], [0, 0, 0]
        edit = dict(edited=[yes], parent=[no])
        parent = dict(edited=[no], parent=[[1, 0, 1]])
        pairs = [dict(available=[4096, 65536], introductions={'4096': edit, '65536': parent}),
                 dict(available=[4096], introductions={'4096': edit})]
        self.assertEqual(_primary(pairs)['pairs'], 1)
        self.assertEqual(_primary(pairs)['mean'], 2)
        self.assertIsNone(_primary(pairs)['standard_error'])

    def test_independent_unit_is_the_origin_pair(self):
        short = _estimate([[1, 1], [1, -1]])
        long = _estimate([[1]*32, [1, -1]*16])
        for key in ('mean', 'standard_error'):
            self.assertEqual(short[key], 0.5)
            self.assertEqual(long[key], short[key])
        self.assertEqual(long['pairs'], 2)

    def test_late_gain_censored_even_if_alive(self):
        values = [226339, 226136, 65530, 287269822926767884, 287269822926766860,
                  287269822926751500, 1, 1, 61, 256, 1, 77, 1, 0, 0, 0,
                  -1, -1, -1, 1, 1, 1]
        g = source._gain(values)
        self.assertIsNone(g['after_512'])
        self.assertEqual(g['elapsed'], 6)
        self.assertEqual(g['terminal'], [1, 1, 1])
        values[-6:-3] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'censoring'):
            source._gain(values)


@unittest.skipUnless(shutil.which('c++'), 'D2 timing requires C++17')
class Native(unittest.TestCase):
    def test_historical_observer_illustration(self):
        # A separate instrumentation of the archive follows a parent-copy
        # shadow through the entrant's own decisions.
        lives, evidence = historical(6000256)
        g = build(donor=6000256)['gain']
        self.assertEqual(evidence['census_rows_matched'], 3)
        self.assertEqual(g['serial'], 146276)
        x = lives[g['serial']]
        self.assertEqual((x.born, x.end, x.slot, x.parent, x.word),
                         (g['tick'], g['end'], g['slot'], g['parent'], int(g['word'])))
        self.assertEqual((x.first_read, x.first_difference), (0, 0))
        family = {g['serial']}
        for i in range(g['serial']+1, len(lives)):
            if lives[i].parent in family:
                family.add(i)
        self.assertEqual(len(family), 3)
        self.assertEqual(max(lives[i].end for i in family), 44282)
        self.assertTrue(all(lives[i].end for i in family))
        self.assertEqual(g['terminal'], [0, 0, 0])

    def test_displaced_birth_and_paired_futures(self):
        with source.compiled() as (helper, index):
            raw = subprocess.run([helper, '7000984', '7000472'], capture_output=True,
                                 check=True, timeout=180).stdout
        pair = source.decode(raw, index, 7000984)
        g = pair['gain']
        self.assertEqual((g['serial'], g['parent'], g['edited_bit']), (151943, 151643, 53))
        self.assertEqual((g['slot'], g['overwritten_by'], g['elapsed']), (12, 151944, 0))
        self.assertEqual(g['alternate_slot'], 135)
        self.assertEqual(pair['placements']['alternate']['resident'], 151551)
        result = summarize([pair], None, False)
        self.assertEqual(result['primary']['mean'], -1/32)
        fresh = result['placement']['fresh']
        self.assertEqual(fresh['actual']['edited_minus_parent']['neither'], 32)
        contrast = fresh['alternate']['edited_minus_parent']
        self.assertEqual((contrast['left_only'], contrast['right_only'], contrast['both']),
                         (2, 0, 4))
        for bad in (b'!' + raw, raw.replace(b'R 0 4096', b'R 1 4096', 1),
                    raw.replace(b'P 0 12 0', b'P 0 12 1', 1), raw[:-50]):
            with self.assertRaises(ValueError):
                source.decode(bad, index, 7000984)

    def test_same_rule_different_births(self):
        with source.compiled(transplant=True) as (helper, index):
            raw = subprocess.run([helper, '2'], capture_output=True,
                                 check=True, timeout=180).stdout
        data = transplant.decode(raw, index, repeats=2)
        result = transplant.summarize(data, raw, index, True)
        a, b = result['births']
        self.assertNotEqual(a['word'], b['word'])
        self.assertEqual(a['rule_id'], b['rule_id'])
        self.assertEqual(a['overwritten_by'], 80530)
        self.assertEqual(b['common_slot_resident'], b['serial'])
        self.assertEqual(len(result['cells']), 16)
        self.assertEqual(result['sham_checks'], 6)
        self.assertEqual(result['proof']['verdict'], 'MATCH')
        self.assertTrue(all(len(item['outcomes']) == 3 for item in result['cells']))
        first, second = result['post_hoc']['traces']
        self.assertEqual((first['switched_bit'], second['switched_bit']), (34, 38))
        self.assertEqual(first['first_difference']['net'], [-1, -10])
        self.assertEqual(second['first_difference']['net'], [-10, -1])
        self.assertEqual(first['observed'], [[10, 8, 0], [22, 19, 0]])
        self.assertEqual(first['exchanged'], list(reversed(first['observed'])))
        self.assertEqual(second['observed'], [[15, 0, 0], [17, 0, 0]])
        self.assertEqual(second['exchanged'], list(reversed(second['observed'])))
        with self.assertRaises(ValueError):
            transplant.decode(raw.replace(b'D 0 25817', b'D 1 25817', 1), index, repeats=2)
        with self.assertRaisesRegex(ValueError, 'decision sequence'):
            transplant.decode(raw.replace(b'U 26152 86 1 1 117', b'U 26152 86 1 1 118', 1),
                              index, repeats=2)
