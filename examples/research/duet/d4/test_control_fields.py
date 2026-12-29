"""Verify additional field exposures without running a simulation."""
import csv
from pathlib import Path
import unittest

from tools.assist import research


HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


class ControlFields(unittest.TestCase):
    def test_control_inventory(self):
        sham = [x for x in rows(HERE/'data/calibration/trials.csv')
                if x['policy'] in ('sham', 'seek_sham') and int(x['feedback'])]
        maps = {int(x['field']) for x in sham if int(x['arm']) & 2}
        self.assertEqual(maps, {0xd4ca1000 + 257*j for j in range(64)})
        self.assertTrue(any((int(x['arm']) & 2) == 0 for x in sham))
        expected = {k ^ 0x80000000: 'sham_patch' for k in maps}
        expected[3957669562 ^ 0x80000000] = 'sham_interleaved'
        expected[0xd4ca1003] = 'kernel'
        expected[0xd4ca1003 ^ 0x80000000] = 'kernel_alternate'
        self.assertEqual(len(expected), 67)
        self.assertEqual(rows(HERE/'reservations/control_fields.csv'),
                         [dict(field=str(k), use=expected[k]) for k in sorted(expected)])

        assigned = set()
        for folder in ('reservations', 'expansion'):
            for path in (HERE/folder).glob('*/assignments.csv'):
                assigned.update(int(x[k]) for x in rows(path) for k in ('seed', 'field'))
        self.assertEqual(len(assigned), 4384)
        self.assertTrue(assigned.isdisjoint(expected))
        with self.assertRaises(ValueError) as caught:
            research.check_public(set(expected))
        self.assertEqual(str(caught.exception),
                         'proposed identifiers already in use '+str(sorted(expected)))
