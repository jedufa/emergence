"""Verify the challenge-only change and the independent fixed-history control."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from . import test_pressure, transfer288 as t
from .expansion import archive


def fixture(living):
    parent, tables = test_pressure.fixture(living)
    parent = dict(block='b05', **{k: str(v) for k, v in parent.items()})
    counts = t.g.hazard_counts(parent['field'])
    tables[0][0]['bad_288'] = counts[288]
    refs = []
    for level in (288, 384):
        for i, mode in enumerate(t.g.MODES):
            trial = tables[2][i]
            row = {k: parent[k] for k in ('block', 'seed', 'field', 'entry_active')}
            row.update({k: trial.get(k, 0) for k in t.g.COUNTS})
            row.update(level=level, mode=mode, hazards=counts[level], at512=living, at2400=living,
                       sha256=trial['sha256'] if living else '', prior=trial['prior'] if living else '')
            refs.append(row)
    if living:
        # A distinct original challenge. Subtract its independent subtotal to recover development.
        refs[2]['decisions'] += 10
        parent['decisions'] = str(int(parent['decisions'])+10)
    return parent, tables, refs


class Transfer(unittest.TestCase):
    def test_only_challenge_play_changes(self):
        original = t.NATIVE.read_text()
        patched = t.substitute(original)
        self.assertNotEqual(patched, original)
        self.assertEqual(patched.replace('challenge,288,false', 'challenge,384,false'), original)
        for changed in (patched, original+original):
            with self.assertRaises(ValueError):
                t.substitute(changed)

    def test_two_independent_copies_and_subtraction(self):
        for living in (0, 1):
            parent, tables, copies = fixture(living)
            row = t.validate(parent, tables, copies)
            self.assertEqual(t.summarize([row], '')['entered_all_histories'], living)
        for i, k, v in [(0, 'sha256', 'e'*64), (1, 'prior', 'e'*64), (1, 'altered', 1),
                        (2, 'decisions', copies[2]['decisions']+1)]:
            changed = deepcopy(copies)
            changed[i][k] = v
            with self.subTest(copy=i, field=k), self.assertRaises(ValueError):
                t.validate(parent, tables, changed)
        tables[0][0]['bad_288'] += 4
        with self.assertRaisesRegex(ValueError, 'challenge pressure count'):
            t.validate(parent, tables, copies)

    def test_primary_sign_and_early_ties(self):
        rows = []
        for i in range(4):
            start, dev, trials = t.validate(*fixture(int(i != 3)))
            start.update(seed=str(i+1), field=str(i+11))
            if i != 3:
                trials['ordered', 16, 'intact']['active'] = 0
            rows.append((start, dev, trials))
        value = t.summarize(rows, '')['primary']
        self.assertEqual((value['wins'], value['losses'], value['ties']), (3, 0, 1))
        self.assertEqual((value['difference_pp'], float(value['p'])), (75, 0.25))

    def test_published_check(self):
        data = t.r.HERE/'data/transfer288'
        self.assertEqual(t.r.digest(data/'receipt.json'),
                         '0c56990d61fe672b16e37afbdbbf994c4a4fa74c1a8df6ea175d81f45adff5b7')
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for group in ('g1', 'g2'):
                archive.unpack(t.r.HERE/'data/expansion'/group/'worlds', root, group, 'worlds')
            result = t.check(root, data, t.r.HERE/'data/gradient')
            self.assertEqual(result, t.r.assist.load(data/'audit.json'))
            expected = {x['seed']: (x['narrow'], x['wide']) for block in t.BLOCKS
                        for x in t.audit.rows(root/block/'circuits.csv')
                        if x['arm'] == 'rotating_scattered' and x['phase'] == 'entry'}
        actual = {x['seed']: (x['narrow'], x['wide']) for x in t.audit.rows(data/'development.csv')
                  if x['history'] == 'fixed'}
        self.assertEqual(actual, expected)
