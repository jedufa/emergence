"""Small envelope regressions and archived receipt checks, without a native build."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from examples.research.duet.autopilot.lifetime.durable import run


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)/'checkpoint1'
        self.identity = (2936007318, 1, b's'*32, b'b'*32)
        self.header = run.envelope(*self.identity)
        # Only the native header is needed to exercise the supervisor.
        self.body = run.NATIVE.pack(0x35435544, 1, self.identity[0], 1, 2400, 24, 14400, 2, 4800)
        run.publish(self.path, self.header, self.body)

    def test_round_trip_and_rejections(self):
        self.assertEqual(self.body, run.restore(self.path, *self.identity))
        seed, _, *identity = self.identity
        run.check_rejections(self.path.parent, seed, identity)
        with self.assertRaises(ValueError):
            run.envelope(seed, 4, *identity)

    def test_resealed_wrong_version_or_schedule(self):
        for index in (1, 2, 3, 4, 5, 6, 8):
            fields = list(run.NATIVE.unpack(self.body))
            fields[index] += 1
            run.publish(self.path, self.header, run.NATIVE.pack(*fields))
            with self.assertRaises(ValueError):
                run.restore(self.path, *self.identity)

    def test_failed_publication_leaves_prior_save(self):
        with patch.object(Path, 'replace', side_effect=OSError('interrupted rename')):
            with self.assertRaises(OSError):
                run.publish(self.path, self.header, b'incomplete')
        self.assertEqual(self.body, run.restore(self.path, *self.identity))


class ReceiptTests(unittest.TestCase):
    def test_archive_and_join_coverage(self):
        result = json.loads(run.RESULT.read_text())
        self.assertEqual(result['panel_sha256'], sha256(run.PANEL.read_bytes()).hexdigest())
        self.assertEqual(set(result['sources']), set(run.MODES))
        self.assertNotEqual(result['sources']['main'], result['sources']['alt'])
        digests = list(result['sources'].values())
        for archive, row in zip(run.assignments(), result['rows'], strict=True):
            for name in ('seed', *run.COUNTS):
                self.assertEqual(int(archive[name]), row[name])
            digests.extend([row['parents_sha256'], row['end_sha256']])
            joins = row['joins']
            if int(archive['active']) == 0:
                self.assertEqual(joins, [])
                self.assertEqual(row['normal_ticks'], 0)
                continue
            first, second, third = joins
            self.assertIn(first['tick'], range(4800, 52801, 2400))
            self.assertGreater(first['newborns'], 0)
            self.assertGreater(second['active_memory'], 0)
            self.assertEqual((second['tick'], third['tick']), (55200, 57600))
            for join in joins:
                self.assertTrue(1 <= join['live'] <= 512)
                self.assertTrue(0 <= join['newborns'] <= join['live'])
                self.assertTrue(0 <= join['active_memory'] <= join['live']-join['newborns'])
                digests.extend([join['state_sha256'], join['next_sha256']])
        for digest in digests:
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
        self.assertEqual(len(set(digests)), len(digests))


if __name__ == '__main__':
    unittest.main()
