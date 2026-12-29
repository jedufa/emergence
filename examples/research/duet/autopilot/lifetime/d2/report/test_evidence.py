"""Protect the main comparisons, the offline report and missing-panel handling."""
import json
from pathlib import Path
import tempfile
import unittest

from .. import __main__ as cli
from . import evidence as e


class Evidence(unittest.TestCase):
    def test_archive(self):
        a = e.archive()
        self.assertEqual((a['members'], a['exposed'], a['people_changed']), (34215, 126, 11))
        self.assertEqual([a[k] for k in ('contexts', 'better', 'worse', 'neutral')], [58380, 107, 102, 128])
        self.assertEqual(a['windows'], [6, -7])
        self.assertEqual(a['ecology'], [342, 30, 3, 11])
        self.assertEqual(a['distinguishable'], dict(level=1, order=279))

    def test_reached_and_scheduled(self):
        p = e.pause()
        self.assertEqual((p['full']['post_correct'], p['full']['post_reached'], p['full']['post_missed']),
                         (46, 46, 2))
        self.assertEqual((p['reset']['post_correct'], p['reset']['post_reached']), (23, 46))
        self.assertEqual((p['full']['net'], p['reset']['net']), (1394, 1163))
        self.assertEqual(sorted(p['switch_gains']), [[6, 5], [6, 8]])

    def test_sample_and_exact_sign(self):
        noise = e.noise()
        self.assertEqual([noise['realized'][key]['net'] for key in ('independent', 'burst')], [56, -1291])
        for law, delta in [('independent', -2.271), ('paired', -19.971),
                           ('eight', -0.531), ('four_pairs', -19.387)]:
            k1, k2 = noise['expectation'][law]
            self.assertEqual(round(k2 - k1, 3), delta)
        self.assertEqual(len(noise['grid']), 5)
        for group in noise['grid'].values():
            self.assertEqual(len(group), 5)
        for row in noise['hazard'].values():
            a, b = map(float, row['optimum'])
            self.assertLessEqual(max(row['net']), b)
            self.assertEqual(round(a, 2), round(b, 2))

    def test_clock_and_access(self):
        study = e.sampling()
        self.assertEqual(study['totals']['one_step'], [-817, -152])
        self.assertEqual(study['totals']['no_bit'], [-223, 344])
        self.assertEqual(len(study['mix']), 12)
        self.assertEqual(study['witnesses']['different_action'], 126)
        self.assertEqual([round(x, 4) for x in e.access().values()], [0, .2296, .4881])

    def test_offline(self):
        r = e.report()
        html = cli.render(r)
        self.assertNotIn('__D2_EVIDENCE__', html)
        self.assertNotIn('<script src=', html)
        data = html.split('<script type="application/json" id="d2">')[1].split('</script>')[0]
        self.assertEqual(json.loads(data), r)
        self.assertNotIn('</script><a>', cli.render(dict(value='</script><a>')))

    def test_pending_or_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'partial.json'
            self.assertIsNone(e.population(p))
            p.write_text(json.dumps({'missing': ['one']}))
            with self.assertRaises(ValueError):
                e.population(p)
