"""Offline stock, loss, feedback and readout regression tests."""
import csv
import json
import unittest

from . import measure, native as n, reset, run, scent, summary


def legacy_lines(record):
    """Expand an archived four-agent fixture into one native stdout section."""
    person = record['person']
    values = [person[k] for k in n.e.PERSON]+person['bridge']+person['hidden']+person['policy']
    lines = ['entry '+' '.join(map(str, values))]
    for i, row in enumerate(record['fixtures']):
        lines.extend([f'fixture {i}', 'step '+' '.join(map(str, row))])
    for path in record['paths']:
        lines.append(f"branch {path['sign']} {n.e.ARMS.index(path['arm'])}")
        lines.extend('step '+' '.join(map(str, record['steps'][j])) for j in path['route'])
    return lines


class LivingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = n.e.assignments()[0]
        cls.sections = {}
        for stock in n.STOCKS:
            path = n.e.HERE/('data/receipts.jsonl' if stock == 'abundant' else f'stock/stock{stock}.jsonl')
            cls.sections[stock] = legacy_lines(json.loads(path.read_bytes().splitlines()[0]))

    def test_existing_four_agent_route(self):
        branches = list(measure.probe(self.archive, self.sections))
        self.assertEqual(len(branches), 60)
        self.assertTrue(all(r['split_tick'] != '' for _, r, _ in branches if r['stock'] != 'abundant'))
        person, row, trace = next((p, r, t) for p, r, t in branches
                                  if (r['stock'], r['arm'], r['polarity']) == ('32', 'switch', -1))
        self.assertEqual((row['uid'], row['correct1'], row['correct2'], row['net']), (174437, 9, 6, -5))
        self.assertTrue(summary.flags(row, {'horizon': len(trace)})['complete_both'])
        self.assertEqual(sum(scent.diagnose(person, row, trace)[k] for k in scent.OUTCOMES), len(trace))

    def test_entry_loss_preserves_stocks_and_controls(self):
        uid = int(self.archive['capture']['agent'])
        lost = {k: [f'lost {uid}'] for k in n.STOCKS}
        branches = list(measure.probe(self.archive, lost))
        self.assertEqual(len(branches), 60)
        for person, row, trace in branches:
            self.assertIsNone(person)
            self.assertEqual((row['ticks'], row['correct1'], row['net'], row['deaths']), (0, 0, 0, 0))
            self.assertFalse(trace)
        lost['8'] = [f'lost {uid+1}']
        with self.assertRaises(ValueError):
            list(measure.probe(self.archive, lost))

    def test_wrong_stock_or_missing_control(self):
        bad = dict(self.sections)
        bad['8'] = bad['16']
        with self.assertRaisesRegex(ValueError, 'stock target'):
            list(measure.probe(self.archive, bad))
        with self.assertRaises(ValueError):
            list(measure.probe(self.archive, dict(self.sections, abundant=self.sections['abundant'][:-1])))

    def test_timing_and_terminal_feedback(self):
        self.assertEqual([summary.band(x) for x in ('', 47, 48, 95, 96)],
                         ['no_entry', 'under48', '48to95', '48to95', '96plus'])
        row = dict(ticks=56, deaths=1, gather=3, gather1=2, gather2=1, rest1=14, rest2=15,
                   positive1=1, negative1=1, positive2=0, negative2=0)
        flags = summary.flags(row, {'horizon': 56})
        self.assertTrue(flags['complete_both'])
        self.assertFalse(flags['complete_both_feedback'])
        self.assertFalse(flags['alive_at_end'])
        self.assertFalse(summary.flags(row, {'horizon': 64})['complete_both'])

    def test_frozen_cue_sign_and_other_winners(self):
        weights = [0]*5+[1, 0]
        base = [0]*7
        self.assertEqual(scent.outcome(base, weights, 0), 'rest_gather')
        self.assertEqual(scent.outcome(base, [0]*5+[-1, 0], 0), 'gather_rest')
        self.assertEqual(scent.outcome(base, base, 0), 'rest_rest')
        self.assertEqual(scent.outcome([0, 3, 0, 0, 0, 0, 0], weights, 0), 'one_other')
        self.assertEqual(scent.outcome([0, 20, 0, 0, 0, 0, 0], weights, 0), 'both_other')
        self.assertEqual(scent.outcome([0, 0, 0, 0, 0, 16, 0], weights, 16), 'rest_gather')


class ReceiptTests(unittest.TestCase):
    def test_reset_score_mechanism(self):
        self.assertEqual(reset.verify(), dict(changes=157, immediate=100, pairs=1280,
                                              rest_gather=91, uids=25))
        with reset.DETAIL.open() as stream:
            detail = next(csv.DictReader(stream))
        cap = next(json.loads(line)['capture'] for line in (n.DATA/'level.jsonl').read_text().splitlines()
                   if json.loads(line)['seed'] == int(detail['seed']))
        scores = reset.values(detail['scores'])
        scores[0] += 1
        with self.assertRaisesRegex(ValueError, 'score decomposition'):
            reset.verify_row(dict(detail, scores=reset.vector(scores)), cap)

    def test_assignment_coverage_and_reductions(self):
        archives, selected, anchors = n.assignments()
        self.assertEqual((len(selected), len(anchors)), (128, 33))
        expected = json.loads((run.DATA/'results.json').read_text())
        names = ('main.sources', 'alt.sources', 'origins.csv', 'branches.csv', 'scent.csv', 'weights.csv')
        inputs = {k: (run.DATA/k).read_bytes() for k in names}
        report, outputs = run.verify(inputs, archives, anchors, expected['alternate'] == 128)
        self.assertEqual((report['origins']['lost'], report['branches']), (384, 7680))
        for name, body in outputs.items():
            self.assertEqual(body, (run.DATA/name).read_bytes(), name)
        truncated = run.decode(inputs['branches.csv'])[:-1]
        with self.assertRaisesRegex(ValueError, 'missing copies'):
            summary.summarize(run.decode(inputs['origins.csv']), truncated)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            summary.summarize(run.decode(inputs['origins.csv']), truncated+truncated[:1])


if __name__ == '__main__':
    unittest.main()
