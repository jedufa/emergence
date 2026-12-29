"""Small algebra, reachability and counterexample tests for the W32 reductions."""
from itertools import product
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from . import reduction as r


LEVEL = [(x, x) for x in (24, 40, 56, 72)]
ORDER = list(product((24, 72), repeat=2))
VOTE = [1, 0, 0, 0, 0, 0, 0]
BLANK = [0]*7


def independent():
    return [[0, -1], [0, 0, -1]], [VOTE, VOTE], BLANK, list(product((1, -1), repeat=2)), LEVEL


def delayed():
    # A two-row difference with a one-step delayed copy. Both signs
    # must be negative to favor action five. The interval box loses the lag.
    links = [[-1, 0], [0, 1, -1], [0, 1, 0, 0], [0, 0, 0, 1, -1]]
    votes = [BLANK, VOTE, BLANK, VOTE]
    base = [1, -9, -9, -9, -9, 0, -9]
    starts = [[-48, v, -48, -48-v] for v in (-522, 486, -234, 198)]
    return links, votes, base, starts, LEVEL


class ReductionTests(unittest.TestCase):
    def compare(self, case, model):
        formula = model['formula']
        for h, z in zip(case[3], model['starts'], strict=True):
            for word in product(range(8), repeat=2):
                raw, state = h, z
                for digit in word:
                    k, bit = divmod(digit, 2)
                    a, raw = r._raw_offer(case, raw, k, bit*5)
                    b, state = r.offer(formula, state, k, bit*5)
                    self.assertEqual((a, r._project(formula, model['rows'], raw)), (b, state))

    def test_signed_copies_constants_clipping_and_ties(self):
        for cues in (LEVEL, ORDER):
            case = ([[1, -1], [-1, 0, -1], [0, 0, 0, 1]],
                    [VOTE, BLANK, BLANK], BLANK,
                    [(v, -v, 7) for v in (-1023, 0, 1, 1023)], cues)
            model = r.reduce_controller(*case)
            self.assertEqual(model['rows'], [0])
            self.compare(case, model)
            case[3][-1] = (1023, 1023, 7)
            rows, _, _ = r._enclosure(case[0], case[3])
            self.assertIn(1, rows)

    def test_nonintegral_decoder_and_unreachable_state(self):
        indices, _, terms = r._basis([[1, 1, 0], [1, -1, 0], [1, 0, 0]])
        self.assertEqual(indices, [0, 1])
        self.assertEqual(terms[-1], [2, 1, 1])
        with self.assertRaisesRegex(ValueError, 'integer image'):
            r._advance({'terms': [[0, 0, 2, 1]]}, [1], 48)

    def test_collisions_reject_every_single_coordinate(self):
        case = independent()
        model = r.reduce_controller(*case)
        self.assertEqual(model['dimension'], 2)
        paths = [('1', '3', '0'), ('2', '3', '0')]
        self.assertEqual(r.verify_witnesses(case, model, paths), 2)
        self.assertEqual(r.verify_witnesses(case, model, paths[:1]), 1)
        with self.assertRaisesRegex(ValueError, 'distinguishing word'):
            r.verify_witnesses(case, model, [('0', '0', '0')])
        self.compare(case, model)

    def test_conditioning_over_all_earned_payments(self):
        # The second row can vary, yet its vote cannot change a reachable choice.
        case = ([[-1, -1], [0, 1, 1]], [[0, 0, 0, 0, 0, -96, 0],
                [-96, 0, 0, 0, 0, 0, 0]], [653, 0, 581, 0, 0, 666, 0],
                [(-102, -969), (42, -1023), (54, -1023), (-90, -981)], LEVEL)
        model, = r.analyze([case], refine=True)
        self.assertEqual(model['method'], 'conditional')
        self.assertEqual(model['linear']['dimension'], 2)
        self.assertEqual(model['dimension'], 1)
        self.compare(case, model)

    @unittest.skipUnless(shutil.which('g++'), 'C++20 compiler required')
    def test_full_enumeration_is_separate_from_bounded_search(self):
        with TemporaryDirectory() as work:
            exe = Path(work)/'witness'
            subprocess.run(['g++', '-std=c++20', '-O2', Path(r.__file__).with_name('witness.cpp'),
                            '-o', exe], check=True)
            pair, scalar = r.analyze([independent(), delayed()], exe, refine=True)
            self.assertEqual(pair['coordinate_lower'], 2)
            self.assertEqual(scalar['method'], 'enumerated')
            self.assertEqual(scalar['dimension'], 1)
            self.assertGreater(scalar['raw_reachable'], scalar['reachable'])
            self.compare(delayed(), scalar)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, 'cue bounds'):
            r.reduce_controller(*independent()[:4], [(12, 85)]*4)
        with self.assertRaisesRegex(ValueError, 'four starts'):
            r.reduce_controller(*independent()[:3], [(0, 0)], LEVEL)
