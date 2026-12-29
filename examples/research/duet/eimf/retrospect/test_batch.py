"""Small recorder tests. The full workflow is exercised by the reproduction command."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..records import encode, seal
from . import batch, configure, run


class Batch(unittest.TestCase):
    def test_published_plan(self):
        plan = batch._plan(Path('/receipt'), 4)
        self.assertEqual(list(batch._index(plan)), list(plan))
        self.assertEqual(plan['minimum'][1], '/receipt/w32.json')
        self.assertEqual(plan['primary'][-1], '2')
        self.assertEqual(len(plan), 13)
        for key in batch._index(plan).values():
            self.assertEqual(len(bytes.fromhex(key)), 32)
        with self.assertRaises(ValueError):
            batch.build(batch.HERE)
        with self.assertRaises(ValueError):
            batch._plan(Path('/receipt'), 0)

    def test_reuse_reseal_and_no_overwrite(self):
        fixed = seal('retrospect.lost', {'status': 'COMPLETE', 'n': 1})
        altered = seal('retrospect.lost', {'status': 'COMPLETE', 'n': 2})
        with TemporaryDirectory() as work, patch.object(batch, '_plan', return_value={'lost': ('lost',)}), \
                patch.object(batch, '_index', return_value={'lost': fixed['sha256']}), \
                patch.object(batch, '_combine', return_value={}), \
                patch('examples.research.duet.eimf.retrospect.run', return_value=fixed) as collect:
            path = Path(work)/'lost.json'
            with self.assertRaises(ValueError):
                batch.build(work, check=True)
            self.assertEqual(collect.call_count, 0)
            report = batch.build(work)
            self.assertEqual(collect.call_count, 1)
            self.assertEqual(report, batch.build(work, resume=True))
            self.assertEqual(report, batch.build(work, check=True))
            self.assertEqual(collect.call_count, 1)
            self.assertEqual(report, batch.build(work))
            self.assertEqual(collect.call_count, 2)
            with self.assertRaises(FileExistsError):
                batch._write(path, altered)
            self.assertEqual(path.read_bytes(), encode(fixed) + b'\n')
            path.write_bytes(encode(altered))
            with self.assertRaisesRegex(ValueError, 'published'):
                batch.build(work, resume=True)
            self.assertEqual(collect.call_count, 2)
            self.assertEqual(path.read_bytes(), encode(altered))
            path.unlink()
            path.symlink_to(Path(work)/'missing')
            with self.assertRaisesRegex(ValueError, 'regular file'):
                batch.build(work, resume=True)

    def test_verify_recomputes_completed_records_and_forbids_reuse(self):
        parser = argparse.ArgumentParser()
        configure(parser)
        fixed = seal('retrospect.lost', {'status': 'COMPLETE', 'n': 1})
        with TemporaryDirectory() as work, patch.object(batch, '_plan', return_value={'lost': ('lost',)}), \
                patch.object(batch, '_index', return_value={'lost': fixed['sha256']}), \
                patch.object(batch, '_combine', return_value={}), \
                patch('examples.research.duet.eimf.retrospect.run', return_value=fixed) as collect:
            summary = run(parser.parse_args(['batch', work]))
            path = Path(work)/'summary.json'
            path.write_bytes(encode(summary))
            self.assertEqual(collect.call_count, 1)
            args = ['--verify', str(path), 'batch', work]
            result = run(parser.parse_args(args))
            self.assertEqual(result['payload']['replayed'], summary['sha256'])
            self.assertEqual(collect.call_count, 2)
            for mode in ('--check', '--resume'):
                with self.assertRaisesRegex(ValueError, 'independent recomputation'):
                    run(parser.parse_args([*args, mode]))
            self.assertEqual(collect.call_count, 2)
