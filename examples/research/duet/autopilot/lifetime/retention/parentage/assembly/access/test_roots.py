"""Small labelled donation examples without historical work files."""

from unittest import TestCase

from . import roots


class RootTests(TestCase):
    def setUp(self):
        # Entrant 1 has two identical sequences with different physical origins.
        # Children 4 and 5 both get slots (2,4). Child 6 gets (2,2) from them.
        self.data = dict(first_child=4, entry=[[1, 'A', 'A'], [2, 'B', 'C'], [3, 'D', 'E']],
                         donors=[[2, 4], [2, 4], [8, 10], [12, 4]], last=[6, 7])

    def test_repeated_donations(self):
        counts, hits = roots.trace(self.data, {('A', 'B')})
        self.assertEqual(hits, [4, 5, 7])
        self.assertEqual(counts, dict(compatible=2, slots=3, available=4, reachable=2,
                                      contacts=4, ways=8, hits=3, hit_pairs=1, endpoint=2,
                                      remaining=2, retained=2, carriers=2, copies=4))

    def test_distinct_entrants_only(self):
        counts, hits = roots.trace(self.data, {('A', 'A')})
        self.assertEqual((counts['compatible'], hits), (0, []))

    def test_duplicate_endpoint(self):
        with self.assertRaises(ValueError):
            roots.trace(dict(self.data, last=[6, 6]), {('A', 'B')})
