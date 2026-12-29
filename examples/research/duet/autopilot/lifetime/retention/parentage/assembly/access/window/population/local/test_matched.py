"""Controls for exact abundance matching, event weights and empty strata."""
from unittest import TestCase

from . import matched as m


class MatchTest(TestCase):
    def test_equal_product_is_not_equal_counts(self):
        a = m.Row((1,1), ('a','b'), (1,6), 1, 200)
        b = m.Row(None, ('a','c'), (2,3), 0, 200)
        study = m.Study()
        study.add([a,b], True)
        result = study.verify(1,1,2)
        for label in m.LABELS:
            self.assertIsNone(result[label]['mean'])
            self.assertIsNone(result[label]['positive'])
            self.assertEqual(result[label]['unsupported'], 1)

    def test_each_event_counts_once(self):
        a = m.Row((1,1), ('a','b'), (1,2), 1, 200)
        b = m.Row(None, ('a','c'), (1,2), 0, 190)
        c = m.Row((1,2), ('c','d'), (1,2), 0, 200)
        d = m.Row(None, ('a','b'), (1,2), 2, 200)
        study = m.Study()
        study.add([a,b], True)
        study.add([a,b], False)
        study.add([c,d], False)
        results = study.verify(2,3,4)
        self.assertEqual(results['matched']['mean'], .5)
        self.assertFalse(results['matched']['positive'])
        self.assertEqual(results['matched']['pooled'], round(2/3,6))
        self.assertEqual(results['last']['mean'], 0)
        self.assertEqual(results['shared']['mean'], 1)
        self.assertEqual(results['original']['events'], 1)
        self.assertEqual(results['shared']['histories'], 1)

    def test_half_and_unmatched(self):
        x = m.Row((3,1), ('a','b'), (1,2), 1, 200)
        y = m.Row(None, ('b','d'), (1,2), 1, 200)
        study = m.Study()
        study.add([x,y], True)
        study.add([x._replace(event=(4,1))], True)
        result = study.verify(2,1,1)['matched']
        self.assertEqual((result['equal'], result['mean'], result['unsupported']), (1,.5,1))
