import unittest
from . import study as s


class Parts(unittest.TestCase):
    def test_registered_counts(self):
        data=s.report()
        self.assertEqual(data,s.v.read(s.d.HERE/'results.json'))
        self.assertEqual(sum(r['paired_failures'] for r in data['blocks']),144)
        self.assertEqual(data['positive_lower_count'],2)
        self.assertTrue(data['all_positive'])

    def test_no_survivors(self):
        r=s.intervals([(0,0,0,0),(10,4,0,-13)])[0]
        self.assertEqual(r['joint_failure_ticks_bounds'],[-13,-13])

    def test_inconsistent_prefix(self):
        with self.assertRaises(ValueError):
            s.intervals([(20,10,2,100),(30,14,1,200)])
