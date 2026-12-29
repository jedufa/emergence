"""Cross-check full-life records and compare short lives to exact integer sums."""
from collections import defaultdict
from pathlib import Path
from fractions import Fraction
import os
import unittest

if __package__:
    from . import census as c
else:
    import census as c


def short(code, offers, initial, arm):
    """Integer probability weights. Never stop or condition on an outcome."""
    digits = list(map(int, code))
    # A state records the hidden sign, private row, energy and two time counters.
    mass = {(0, bit, initial, 0, 0): 1 for bit in (0, 1)}
    total = 2
    for offer in range(offers):
        if offer:
            nxt = defaultdict(int)
            for x, w in mass.items():
                z, sign, e, ticks, attempts = x
                for d in range(6):
                    weight = w*(20 if d == 0 else 1)
                    if d and e > 0:
                        grab = bool(digits[z] & 2)
                        z = digits[6*z+10]
                        e -= 10 if grab else 1
                        attempts += grab
                        ticks += 1
                    limit = (20 if d else 0) if arm == 'after' else (0 if d else 5)
                    nxt[z, sign, e, ticks, attempts] += weight*(128-limit)
                    if limit:
                        nxt[z, 1-sign, e, ticks, attempts] += weight*limit
            total *= 25*128
            mass = nxt
        nxt = defaultdict(int)
        for x, w in mass.items():
            z, sign, e, ticks, attempts = x
            if e <= 0:
                nxt[x] += 16*w
                continue
            for cue in (0, 1):
                take = bool(digits[z] & (1 << (cue*2)))
                for error, weight in [(0, 7), (1, 1)]:
                    pay = take and ((cue ^ error) == sign)
                    end = e + 19*pay - 9*take - 1
                    row = digits[8 + 6*z + cue*4 + int(pay)]
                    nxt[row, sign, end, ticks+1, attempts] += weight*w
        total *= 16
        mass = nxt
        c.check(total == sum(mass.values()), 'integer mass')
    value = [0]*5
    for (_, _, e, ticks, attempts), w in mass.items():
        fields = (e > 0, e-initial, ticks, max(-e, 0), attempts)
        for i, v in enumerate(fields):
            value[i] += v*w
    return tuple(x/total for x in value)


class Access(unittest.TestCase):
    def test_exact(self):
        root = Path(os.environ.get('D2_TIMING_ROOT', c.ROOT))
        base, _, neighbors = c.variants(root)
        tables = [base, *neighbors.values(), *c.simple(root).values(),
                  '7'*8 + '0'*48, '3'*8 + '0'*48, '6'*8 + '0'*48, '0'*56]
        jobs = [(code, 3, initial) for code in tables for initial in (1, 10, 64)]
        for (code, n, start), answers in zip(jobs, c.solve(jobs), strict=True):
            for key, values in answers.items():
                for x, y in zip(values, short(code, n, start, key), strict=True):
                    self.assertAlmostEqual(x, y, places=10)

    def test_b_response(self):
        # Post-census mechanism check. Reach a B preference via a voluntary A loss.
        root = Path(os.environ.get('D2_TIMING_ROOT', c.ROOT))
        base, _, neighbors = c.variants(root)
        for early in (True, False):
            p = Fraction(1, 2)
            for i in (-1, 0, 1, 2):
                if i == (1 if early else 2):
                    p += Fraction(5, 32)*(1-2*p)
                # A loss, B gain, B gain all favor B, then the B loss.
                p = 7*p/(1+6*p) if i < 2 else p/(7-6*p)
            self.assertAlmostEqual(float(Fraction(1, 8)+Fraction(3, 4)*p),
                                   0.7475 if early else 0.4488350419384902)
            for code in (base, neighbors[90]):
                x = tuple(map(int, code))
                for gap in range(1, 6):
                    z = 0
                    prefix = [(0, 0), (2, 1)]
                    if early:
                        prefix.extend([(1, 0)]*gap)
                    prefix.append((2, 1))
                    if not early:
                        prefix.extend([(1, 0)]*gap)
                    for cue, win in prefix:
                        self.assertEqual(bool(x[z] & (1 << cue)), cue != 1)
                        z = x[8+6*z+2*cue+win]
                    self.assertEqual(x[z], 4)
                    self.assertEqual(x[x[13+6*z]], 4)
                    self.assertEqual(x[x[12+6*z]], 4 if early and code != base else 1)

    def test_census(self):
        rows = c.records(c.HERE/'neighbors.csv')
        controls = {v['policy']: v for v in c.records(c.HERE/'controls.csv')}
        self.assertEqual(len(rows), 168)
        accepted = [x for x in rows if x['result'] != 'rejected']
        self.assertEqual(len(accepted), 160)
        for arm in c.ARMS:
            joint = set(range(168))
            for metric, delta in zip(c.FIELDS, c.TOL):
                field = f'{arm}_{metric}'
                best = max(accepted, key=lambda x: float(x[field]))
                self.assertEqual(best['bit'], '90')
                self.assertEqual(best['result'], 'retained_both')
                self.assertLess(float(best[field]), float(controls['gap_reset_2_A'][field]))
                threshold = float(controls['original'][field])
                joint &= {int(x['bit']) for x in accepted if float(x[field]) > threshold + delta}
            self.assertEqual(len(joint), 9 if arm == 'after' else 10)
            self.assertEqual(sum(rows[i]['result'] == 'retained_both' for i in joint), 4)
            self.assertEqual(sum(float(row[f'{arm}_blank_gathers']) > 0 for row in accepted), 13)


if __name__ == '__main__':
    unittest.main()
