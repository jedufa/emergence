"""Lossless block restoration and independent structural checks."""
from pathlib import Path
import tempfile
import unittest

from . import audit, gradient, run as r
from .expansion import archive


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root=Path(cls.temp.name)
        cls.path=r.HERE/'data/expansion'
        cls.report=archive.materialize(cls.path,cls.root)

    def test_population_and_diagnostics(self):
        report=self.report
        self.assertEqual(report['origins'],128*len(report['blocks']))
        self.assertEqual(report['blocks'],list(archive.campaign.BLOCKS[:len(report['blocks'])]))
        self.assertEqual(report['worlds'],2*report['origins'])
        self.assertEqual(report['readings']['entrants'],85)
        self.assertEqual(report['readings']['entry']['totals']['eligible'],7044)
        section=report.get('mechanisms',report.get('interim_mechanisms'))
        for x in section.values():
            self.assertEqual(x['control']['copies'],2*x['carriers'])
            self.assertLessEqual(x['control']['changed'],x['control']['available'])
            self.assertLessEqual(len(x['hits']),x['carriers'])
        data=archive.describe_blocks(self.root,archive.GROUPS['g1'],True)
        self.assertEqual(data['mechanisms']['narrow']['hits'],[])
        self.assertEqual(data['mechanisms']['wide']['hits'],[])
        self.assertEqual(data['contrast']['losses'],177)
        self.assertEqual(data['contrast']['wins'],0)

    def test_repack_and_detect_section_drift(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/'worlds'
            archive.package(self.root,folder,'g1','worlds')
            for path in folder.iterdir():
                self.assertEqual(path.read_bytes(), (self.path/'g1/worlds'/path.name).read_bytes())
            with (folder/'results.csv').open('ab') as stream:
                stream.write(b'extra\n')
            with self.assertRaisesRegex(ValueError,'extra rows'):
                archive.unpack(folder,Path(name)/'copy','g1','worlds')

    def test_choose_pressure_without_controller_results(self):
        counts=dict(zip(gradient.LEVELS,[12,10,7,5,4,0],strict=True))
        self.assertEqual(gradient.choose(counts,12),240)
        self.assertEqual(gradient.grid('check',dict(selected=384)),(384,))
        self.assertEqual(gradient.grid('check',dict(selected=240)),(240,384))
        with self.assertRaises(ValueError):
            gradient.choose(counts,11)
        x=next(x for x in audit.rows(self.root/'b01/results.csv') if x['entry_active']=='0')
        y=gradient.one(None,None,dict(block='b01',**x),(144,))[0]
        with self.assertRaisesRegex(ValueError,'no entry'):
            gradient.validate(dict(block='b01',**x),dict(y,active=1),144,'intact')
