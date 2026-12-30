"""Reader, catalog, interval and cross-origin regressions."""
from contextlib import nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.assist import parser as agent
from .. import records
from ..__main__ import parser
from . import run
from .d2 import sweep
from .d2.machine import canonical
from .d2.replay import Unavailable
from .w32 import discover


class Readers(unittest.TestCase):
    def test_interchange(self):
        cmd = ['retrospect', 'd2', 'compare', '801273384651227916', '810280583905968908']
        result = run(parser().parse_args(cmd))
        args = agent().parse_args(['investigate', *cmd])
        self.assertEqual(args.handler(args), result)
        self.assertEqual(result['payload']['witness'], 'b.b.A.A')
        self.assertFalse(result['execution_authority'])
        with TemporaryDirectory() as work:
            prior = Path(work)/'prior.json'
            prior.write_bytes(records.encode(result))
            replay = ['retrospect', '--verify', str(prior), *cmd[1:]]
            self.assertEqual(run(parser().parse_args(replay))['payload']['replayed'], result['sha256'])
            prior.write_bytes(records.encode(records.seal('retrospect.d2.compare', {'verdict': 'EQUAL'})))
            with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                run(parser().parse_args(replay))

    def test_index_rejects_resealed_or_partial(self):
        source = dict(ledger=discover.GAPS, panel=discover.PANEL, initial_matrix=discover.MACHINES)
        with self.assertRaises(ValueError):
            discover.find(source)
        data = dict(formulas={'a': {}}, cases=[
            dict(origin=2, uid=3, id='a', model=dict(dimension=2), first_pass='unknown'),
            dict(origin=1, uid=3, id='a', model=dict(dimension=1), first_pass='row')])
        pin = records.digest(data)
        source.update(catalog_sha256=pin, catalog=data)
        with patch.object(discover, 'REFERENCE', pin):
            self.assertEqual(discover.find(source, formula='a', limit=1)['matched'], 2)
            self.assertEqual(discover.find(source, residual=True)['matched'], 1)
            self.assertEqual(discover.find(source, case=(1, 3))['cases'][0]['origin'], 1)
            self.assertEqual(discover.find(source, case=(7, 3))['status'], 'NO_INDEX_MATCH')
            data['cases'].pop()
            source['catalog_sha256'] = records.digest(data)
            with self.assertRaises(ValueError):
                discover.find(source)

    def test_same_rule_different_origins(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        index = sweep.Index(db)
        graph = b''.join(canonical(0))
        index.add([(graph, 0, 4, 3, 0, 0)])
        index.add([(graph, 0, 2, 1, 0, 0)])
        report = index.report('free', 1)
        self.assertEqual(report['gained_in_multiple_origins'], 1)
        self.assertEqual(report['gained_but_absent_at_every_cutoff'], 1)
        self.assertEqual(report['ranked'][0]['gains'], 4)
        self.assertEqual(report['ranked'][0]['origins_with_gains'], 2)
        self.assertEqual(index.report('free', 0)['ranked'], [])

    def test_sweep_refuses_to_drop_origins(self):
        for interval in ((6000511, 2), (7001024, 1), (6000000, 0)):
            with self.assertRaises(ValueError):
                sweep.build(*interval)
        with patch.object(sweep, 'compiled', return_value=nullcontext(None)), \
                patch.object(sweep, 'replay', side_effect=Unavailable('MISSING_EVIDENCE', 'case absent')):
            result = sweep.build(6000000, 2)
            self.assertEqual(result['status'], 'UNKNOWN')
            self.assertNotIn('ranked', result)
