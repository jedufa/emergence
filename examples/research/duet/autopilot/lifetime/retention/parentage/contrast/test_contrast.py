"""Public checks use only aggregate counts, public inputs and synthetic comparisons."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from . import history as h, native, run, transfer


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.result = json.loads((native.HERE/'results.json').read_bytes())

    def test_clean_checkout(self):
        with patch.object(native, 'replay', side_effect=AssertionError):
            data = run.verify()
        coverage = data['coverage']
        self.assertEqual((coverage['actors'], coverage['events'], coverage['decisions']), (2,3,689))
        self.assertEqual((coverage['substitutions'], coverage['target'], coverage['long_cases']),
                         (220,9,7))
        self.assertEqual(coverage['longest_delay'], 371)

    def test_only_declared_aggregate_fields(self):
        for value in ([], {}, 'extra', True, -1):
            changed = deepcopy(self.result)
            changed['counts']['transfer']['winners'] = value
            with self.assertRaises(ValueError):
                run.validate(changed)
        for obj in (self.result, self.result['counts'], self.result['counts']['coverage'],
                    self.result['hashes']):
            obj['unexpected'] = 1
            with self.assertRaises(ValueError):
                run.validate(self.result)
            del obj['unexpected']

    def test_coverage_and_source_errors(self):
        changed = deepcopy(self.result)
        changed['counts']['coverage']['substitutions'] += 1
        with self.assertRaises(ValueError):
            run.validate(changed)
        self.result['hashes']['main'] = self.result['hashes']['alt']
        with self.assertRaises(ValueError):
            run.validate(self.result)

    def test_mechanism_and_sensitivity(self):
        counts = self.result['counts']
        t = counts['transfer']
        self.assertEqual((t['evaluated'], t['winners'], t['scores'], t['earlier']),
                         (79712,39744,39744,32))
        self.assertEqual((t['handoffs'], t['same_row'], t['gather_only']), (3,4,7))
        s = counts['sensitivity']
        self.assertEqual((s['amount_tests'], s['thresholds_met'], s['other_responses']), (736,7,0))
        self.assertEqual((s['short_opportunities'], s['short_responses']), (5,1))

    def test_interrupted_build_cleans_external_work(self):
        visited = []

        def interrupt(work, mode, rows, customize):
            visited.append(work)
            self.assertFalse(work.resolve().is_relative_to(native.base.n.d5.REPO.resolve()))
            self.assertEqual(work.stat().st_mode & 0o077, 0)
            (work/'test').touch()
            raise InterruptedError

        with patch.object(native.base, 'run', side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                native.replay()
        self.assertEqual(len(visited), 1)
        self.assertFalse(visited[0].exists())

    def test_reciprocal_transfer_and_tie(self):
        self.assertEqual(transfer.mix((0,0,0), (1,1,1), 5), (1,0,1))
        self.assertEqual(transfer.minimal([3,5,7]), '12/13')
        a, b = [0]*7, [0]*7
        a[0], b[0], b[5] = 2, 2, 3
        self.assertEqual(transfer.motors(a,b), [5])
        b[5] = b[0]
        self.assertEqual(transfer.motors(a,b), [])

    def test_unit_response_on_synthetic_readings(self):
        archive = json.loads(h.r.source.SOURCE.read_bytes())
        pairs, _ = h.b.f.ancestry(archive)
        for uid in h.BORN:
            circuit = h.Circuit(uid, pairs[uid])
            a = b = (0,)*circuit.width
            for i in range(12):
                reading = 20+i%3
                a = circuit.advance(a, reading)
                b = circuit.advance(b, reading+int(not i))
                self.assertEqual(tuple(y-x for x,y in zip(a,b,strict=True)), circuit.response(i,1))
