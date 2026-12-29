"""Synthetic pressure ledgers and independent schedule checks. Never execute a world."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import unittest

from . import pressure as p


def fixture(living):
    who = dict(seed='1', field='1315190545')
    digest = sha256(b'frame').hexdigest()

    def counts(t, n):
        x = dict.fromkeys(p.PHYSICAL, 0)
        x.update(who, ticks=t, decisions=t+255 if t else 0, active=n, retained=n,
                 sha256=digest, prior=digest if n else p.EMPTY)
        return x

    start = dict(counts(p.SHARED if living else 200, living), at2400=living, at4800=living,
                 prefix=digest, **p.hazards(who['field']))
    development, challenges = [], []
    for i, history in enumerate(p.HISTORIES):
        x = counts(p.ENTRY if living else 200, living)
        development.append(dict(x, history=history, bands=p.schedule(who['field'])[i],
                                middle=living, before_neutral=living))
        for rate, mode in p.TESTS:
            trial = counts(p.END if living else 0, living)
            if not living and challenges:
                trial.update(sha256='', prior='')
            challenges.append(dict(trial, history=history, rate=rate, mode=mode, altered=0,
                                   balanced=living, status='observed' if living else 'no_entry'))
    first, ref = development[0], challenges[0]
    parent = {k: first[k]+ref[k] for k in p.TOTALS}
    parent.update(who, prefix_sha256=digest, entry_sha256=digest, entry_prior_sha256=first['prior'],
                  normal_sha256=digest, normal_prior_sha256=ref['prior'], at2400=living, at4800=living,
                  entry_active=living, active=living, challenge_ticks=ref['ticks'], challenge_births=0)
    return parent, [[start], development, challenges]


class PressureTests(unittest.TestCase):
    def test_histories_and_exposure(self):
        fixed, ordered, perm = p.schedule(1315190545)
        self.assertEqual(ordered, 'L'*11+'H'*11+'MM')
        self.assertEqual(perm, 'LLLHLLLHHLLLHHHHHHHLLHMM')
        self.assertEqual(Counter(ordered), Counter(perm))
        self.assertNotEqual(perm, p.schedule(1315205528)[2])
        h = p.hazards(1315190545)
        self.assertEqual(list(h.values()), [88, 132, 168, 388])
        self.assertEqual(p.planned(h, ordered), p.planned(h, perm))
        self.assertNotEqual(p.planned(h, fixed), p.planned(h, ordered))
        self.assertEqual(p.SHARED+len(perm)*p.CYCLE, p.ENTRY)
        for rate in (8, 16):
            offsets = [(p.ENTRY//8+t//rate) % 256 for t in range(p.END)]
            self.assertEqual(offsets[0], (p.ENTRY//8) % 256)
            self.assertEqual(Counter(offsets[:p.BALANCED]), dict.fromkeys(range(256), 48))
            self.assertNotEqual(len(set(Counter(offsets).values())), 1)

    def test_early_losses_count_once(self):
        result = p.summarize([p.validate(*fixture(0))])
        self.assertEqual(result['physical_ticks'], 200)
        self.assertEqual(result['lost_before_fork'], 1)
        for x in result['histories'].values():
            self.assertEqual(x['entrants'], 0)
            self.assertEqual(x['joint_terminal'], 0)
        for pair in result['joint_occupancy'].values():
            self.assertEqual(pair['active']['ties'], 1)

    def test_matched_losses_rescues_and_rollover(self):
        parent, tables = fixture(1)
        # An intact loss after the balanced checkpoint. Latest-only rescues it.
        tables[2][4].update(active=0, retained=0, prior=p.EMPTY, ticks=13000, decisions=13000)
        # Loss under removal in the opposite history.
        tables[2][11].update(active=0, retained=0, prior=p.EMPTY, ticks=12900, decisions=12900)
        output = p.summarize([p.validate(parent, tables)])
        pair = output['joint_occupancy']['permuted_vs_ordered']
        self.assertEqual(pair['active']['wins'], 1)
        self.assertEqual(pair['balanced']['ties'], 1)
        histories = output['histories']
        self.assertEqual(histories['ordered']['trials']['8_latest']['rescues'], 1)
        self.assertEqual(histories['permuted']['trials']['16_latest']['losses'], 1)
        self.assertEqual(output['physical_ticks'], 3*p.ENTRY-2*p.SHARED+12*p.END-2900)

    def test_invalid_fork_or_perturbed_reference(self):
        parent, tables = fixture(1)
        for table, index, key, value in [(0, 0, 'bad_96', 0), (1, 2, 'bands', 'M'*24),
                                         (1, 0, 'sha256', '1'*64), (2, 0, 'altered', 1),
                                         (2, 3, 'balanced', 0), (2, 3, 'retained', 2),
                                         (2, 3, 'field', '0'), (2, 7, 'rate', 8)]:
            changed = deepcopy(tables)
            changed[table][index][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.validate(parent, changed)
        with self.assertRaises(ValueError):
            p.validate(parent, [*tables[:2], tables[2][:-1]])
