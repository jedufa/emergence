"""Independent likelihoods and direct replay of the finite-order challenge."""
import csv
from fractions import Fraction
from pathlib import Path
import unittest

if __package__:
    from . import examine as e
else:
    import examine as e


def payment(story, arm):
    """Integer masses of A-good and B-good worlds, in units of common weight."""
    a = b = 1
    delay = False
    for char in story+'?':
        if char == '-':
            delay = True
            continue
        if arm == 'after' and delay:
            a, b = 27*a+5*b, 5*a+27*b
        if arm == 'between' and not delay:
            a, b = 123*a+5*b, 5*a+123*b
        delay = False
        if char == 'G':
            a *= 7
        elif char == 'L':
            b *= 7
    return Fraction(7*a+b, 8*(a+b))


def raw(code, story, k, delay):
    """Read digits directly. Return pre-loss row, balance, and choice signs."""
    x = tuple(map(int, code))
    z, energy = 0, 64
    for char in story[:-1].replace('-', '_'*delay):
        cue = {'.': 2-k, '_': 1}.get(char, k)
        action = bool(x[z] & (1 << cue))
        if action != (char in 'GL'):
            return None
        energy += (9 if char == 'G' else -10) if action else -1
        z = x[8+z*6+cue*2+int(char == 'G')]
        if energy <= 0:
            return None

    def choice(i):
        return {1 << k: 1, 1 << (2-k): -1}.get(x[i] & 5, 0)
    if energy <= 10 or not (x[z] & (1 << k)):
        return None
    addr = 8+z*6+2*k
    return z, energy-10, choice(z), choice(x[addr+1]), choice(x[addr])


def verify_files(root, output, first=False):
    """Cross-check the reported split witnesses without the screen's replay code."""
    source = {}
    for cohort in (['first'] if first else e.START):
        with (Path(root)/cohort/'draws.csv').open() as f:
            for x in csv.DictReader(f):
                source[x['pool'], x['arm']] = x['code']
    entries = set()
    with (Path(output)/'witnesses.csv').open() as f:
        for x in csv.DictReader(f):
            pool, arm = x['pool'], x['arm']
            entry = pool, arm, x['test'], x['response']
            e.check(entry not in entries, 'duplicate witness')
            entries.add(entry)
            code = source[pool, arm]
            k = 0 if x['food'] == 'A' else 2
            keep = 1 if x['response'] == 'target' else -1
            high, low = x['first'], x['second']
            for text, key in [(high, 'pay_first'), (low, 'pay_second')]:
                e.check(round(float(payment(text, arm)), 9) == float(x[key]), 'posterior')
            for j, d in enumerate(range(1, 6) if '-' in high else [0]):
                a = raw(code, high, k, d)
                b = raw(code, low, k, d)
                e.check(a and b and a[1] == b[1] and a[0] != b[0], 'copy state')
                e.check(a[2:] == (1, 1, keep) and b[2:] == (1, 1, -keep), 'split')
                e.check(a[0] == int(x['row_first'][j]) and b[0] == int(x['row_second'][j]), 'row')
    with (Path(output)/'flags.csv').open() as f:
        flags = list(csv.DictReader(f))
    e.check(len(flags) == len(source), 'wrong denominator')
    expected = {(x['pool'], x['arm'], kind, status) for x in flags
                for kind in e.KINDS for status in ('target', 'reverse')
                if x[kind+'_'+status] == '1'}
    e.check(entries == expected, 'missing witness')
    return len(entries)


class Order(unittest.TestCase):
    def test_control(self):
        for k in e.FOODS:
            base = e.control(k)
            alt = e.control(k, True)
            self.assertEqual(sum((int(a)^int(b)).bit_count() for a, b in zip(base, alt)), 1)
            for x, second in [(base, -1), (alt, 1)]:
                t = e.machine(x)
                self.assertTrue(e.timing(t))
                for d in range(1, 6):
                    a, b = [raw(x, prefix+'GL', k, d) for prefix in e.PRIMARY]
                    self.assertEqual(a[1:], (62-d, 1, 1, 1))
                    self.assertEqual(b[1:], (62-d, 1, 1, second))
                    self.assertEqual(raw(x, 'G-GL', k, d)[-1], 1)
                    self.assertEqual(raw(x, 'GG-L', k, d)[-1], -1)
        self.assertEqual(len(e.verify()), 4)

    def test_bank(self):
        for arm, expected in [('after', (1, 0, 1011)), ('between', (1, 317, 1322))]:
            bank = e.candidates(arm)
            self.assertEqual(tuple(map(len, bank.values())), expected)
            for kind, pairs in bank.items():
                self.assertEqual(len(set(pairs)), len(pairs))
                for a, b in pairs:
                    self.assertNotEqual(a, b)
                    self.assertEqual(sorted(a), sorted(b))
                    self.assertEqual(a.replace('L', 'G'), b.replace('L', 'G'))
                    for story in (a, b):
                        self.assertLessEqual(len(story.replace('-', ''))+2, 10)
                        probabilities = tuple(payment(story+suffix, arm) for suffix in ('G', 'GL', 'GG'))
                        self.assertEqual(probabilities, e.observer(arm, story))
                        self.assertGreater(min(probabilities[0], probabilities[2]), Fraction(53, 100))
                    if kind != 'primary':
                        self.assertEqual('-' in a, kind == 'pause')
                        self.assertGreater(payment(a+'GL', arm), Fraction(53, 100))
                        self.assertLess(payment(b+'GL', arm), Fraction(47, 100))

    def test_primary(self):
        for arm, targets in [('after', (0.643312102, 0.356687898)),
                             ('between', (0.457926597, 0.457926597))]:
            self.assertEqual(tuple(round(float(payment(x+'GL', arm)), 9) for x in e.PRIMARY), targets)
        forced = '7'*8 + '0'*48
        self.assertIsNone(e.path(e.machine(forced), 'L-G', 0))
        impossible = '0'*56
        flags, examples = e.classify(e.machine(impossible), 'after')
        self.assertFalse(any(flags.values()))
        self.assertFalse(examples)


if __name__ == '__main__':
    unittest.main()
