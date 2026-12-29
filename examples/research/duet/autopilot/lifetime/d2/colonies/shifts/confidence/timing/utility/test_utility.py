"""Small synthetic schedules only. Does not read the experimental cohorts."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import evaluate as e
else:
    import evaluate as e


def design(k=0):
    """First win → 1. Early gap → 2. Next win → 4, or 3 before a late gap."""
    x = [1 << k]*6 + [1 << (2-k), 0] + [0]*48
    for z, win in ((0, 1), (1, 3), (2, 4)):
        x[9+6*z+2*k] = win
    for z, dst in ((1, 2), (2, 2), (3, 5), (5, 5)):
        x[10+6*z] = dst
    x[8+6*5+2*k] = 6
    return ''.join(map(str, x))


def synthetic(i):
    return 100+i, 1000+i, 10000+i, 100000+i


def rows(summary, name):
    return list(csv.DictReader(io.StringIO(summary[name+'.csv'])))


class Selection(unittest.TestCase):
    def test_histories(self):
        for food in (0, 2):
            t = e.machine(design(food))
            self.assertTrue(e.placement(t, food))
            self.assertFalse(e.placement(t, 2-food))
        # A forced gather on the early blank, a missing second gain,
        # and a dependence on only the first blank must all fail.
        for site, digit in [(1, '3'), (2, '4'), (22, '6')]:
            code = design()
            bad = code[:site]+digit+code[site+1:]
            self.assertFalse(e.placement(e.machine(bad), 0))
        with self.assertRaises(ValueError):
            e.machine('2'*56)

    def test_ranking(self):
        items = [e.Example(p+i, arm, n, design(k))
                 for arm in e.ARMS for p in e.STARTS.values()
                 for i in range(10) for n, k in ((3, 2), (3, 0))]
        chosen, summary = e.select(items)
        self.assertEqual(len(chosen), 32)
        self.assertEqual(e.select(reversed(items))[0], chosen)
        self.assertTrue(all(x.code == design(0) for x in chosen))
        self.assertEqual(summary['first']['between'], dict(qualifying_pools=10, selected=8))
        chosen, summary = e.select(items[:1]+[e.Example(13000000, 'between', 4, design(0))])
        self.assertEqual(chosen[0].occupants, 4)
        self.assertEqual(summary['repeat']['after']['selected'], 0)
        with self.assertRaises(ValueError):
            e.select(items + [items[0]])

    def test_read(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            paths = [folder/k for k in e.STARTS]
            for file, base in zip(paths, e.STARTS.values()):
                file.write_text('pool,arm,probe,direction,occupants,draw,code,foods,meals\n'
                                f'{base},after,GGL,early_keep,3,0,{design()},AAA,GGL\n'
                                f'{base},after,GGL,late_keep,2,0,{design()},AAA,GGL\n'
                                f'{base},after,LGGL,early_keep,2,0,{design()},AAAA,LGGL\n')
            self.assertEqual(len(list(e.read_candidates(paths))), 2)
            with self.assertRaises(ValueError):
                list(e.read_candidates(paths[::-1]))
            file = folder/'seeds.csv'
            file.write_text('schedule,payment,decoy,shuffle\n100,1000,10000,100000\n')
            self.assertEqual(e.seeds(file), [synthetic(0)])
            with self.assertRaises(ValueError):
                e.evaluate([], [(1, 2, 1, 4)])


class Schedules(unittest.TestCase):
    def test_timing(self):
        direct, after = [e.tape(synthetic(0), k) for k in e.ARMS]
        self.assertEqual(direct.switches, (17, 59, 64, 73, 97, 129))
        self.assertEqual(after.switches, (16, 50, 91, 98, 109, 113, 131, 142))
        self.assertEqual(direct.windows, (12, 5))
        self.assertEqual(after.windows, (12, 12))
        self.assertEqual([x[0] for x in direct.events], [x[0] for x in after.events])
        for life in (direct, after):
            index = [i for i, step in enumerate(life.events) if step[0] != 1]
            self.assertEqual(len(index), 192)
            self.assertEqual((index[0], index[-1]), (0, len(life.events)-1))
            self.assertEqual(sum(x[1] for x in life.events), sum(x[3] for x in life.events))
            self.assertTrue(all(not any(x[1:]) for x in life.events if x[0] == 1))
            self.assertTrue(all(1 <= b-a <= 6 for a, b in zip(index, index[1:])))
            for j in life.switches:
                self.assertEqual(index[j]-index[j-1] > 1, life is after)
            for win, n in enumerate(life.windows, 1):
                self.assertEqual(sum(x[-1] == win for x in life.events), n)

    def test_true_cost_and_control_bit(self):
        # A decoy gain at the first event would retain A and lose a second time.
        t = dict(e.alternatives())['immediate_1_A']
        x = e.Life(((0, False, True, False, 0), (0, False, False, True, 0)), (), (0, 0))
        self.assertEqual(e.play(t, x, 'true')[:2], (1, -11))
        self.assertEqual(e.play(t, x, 'decoy')[:2], (0, -20))
        self.assertEqual(e.play(t, x, 'shuffle')[:2], (1, -11))
        # A lethal loss is charged fully and all later opportunities are missed.
        y = e.Life(((0, False, False, False, 0),)*192, (3, 8), (5, 12))
        grab = dict(e.alternatives())['take_signed']
        self.assertEqual(e.play(grab, y)[:5], (0, -70, 7, 0, 0))
        good = e.Life(((0, True, False, True, 0),)*192, (3, 8), (5, 12))
        self.assertEqual(e.play(grab, good)[:5], (192, 1728, 192, 1, 1))

    def test_competitors_and_pairs(self):
        policies = dict(e.alternatives())
        self.assertEqual(len(policies), 16)
        loss = (0, False, False, False, 0)
        gain = (0, True, True, True, 0)
        x = e.Life((gain, e.BLANK, loss, gain), (), (0, 0))
        self.assertEqual(e.play(policies['strength_2_A'], x)[1], 7)
        self.assertEqual(e.play(policies['gap_reset_2_A'], x)[1], -3)
        u = e.Scores((192, -10), [(192, -10), (0, 0)])
        v = e.Scores((0, -20), [(0, 0), (0, -20)])
        self.assertEqual(e.compare(u, v), [50, 50, 5, 15])

    def test_raw_genome_replay(self):
        # A separate event reader uses the raw digits, the signed index and
        # counterfactual payment, without prepared windows or lookup rows.
        for code in (design(), design(2), '7'*8 + '0'*48, '0'*56):
            digits = tuple(map(int, code))
            for arm in e.ARMS:
                for seed in (0, 1, 63):
                    x = e.tape(synthetic(seed), arm)
                    for mode in e.FEEDBACK:
                        balance, state = 64, 0
                        hits = []
                        for cue, pay, alt, scrambled, _ in x.events:
                            eat = bool(digits[state] & (1 << cue))
                            if cue != 1:
                                hits.append(eat == pay)
                            balance -= 1
                            if eat:
                                balance += 10 if pay else -9
                            if balance <= 0:
                                break
                            signal = dict(true=pay, decoy=alt, shuffle=scrambled)[mode]
                            state = digits[8 + 6*state + 2*cue + int(eat and signal)]
                        second = len(x.switches) > 1 and x.switches[1] < len(hits)
                        score = [sum(hits), balance - 64, len(hits), balance > 0, second]
                        for i in range(2):
                            start = x.switches[i] if i < len(x.switches) else 192
                            stop = x.switches[i+1] if i+1 < len(x.switches) else 192
                            span = hits[start:min(stop, start+12)]
                            score.extend([sum(span), len(span)])
                        self.assertEqual(e.play(e.machine(code), x, mode), tuple(score))

    def test_empty_eligibility(self):
        out = e.evaluate([], [synthetic(0)])
        self.assertFalse(rows(out, 'selected'))
        self.assertFalse(rows(out, 'contrasts'))
        self.assertTrue(all(not row['pool'] for row in rows(out, 'scores')))
        for filename, contents in out.items():
            if filename.endswith('.csv'):
                header = contents.splitlines()[0].split(',')
                self.assertEqual(len(header), len(set(header)))

    def test_partition(self):
        assignments = [synthetic(i) for i in (0, 1, 63)]
        evidence = e.evaluate([e.Example(13000000, 'after', 1, design())], assignments)
        summary = json.loads(evidence['summary.json'])
        self.assertFalse(summary['frozen_seeds'])
        self.assertEqual(summary['comparisons']['after']['between']['ge2'], dict(n=0))
        self.assertEqual(len(rows(evidence, 'contrasts')), 6)
        for test in e.ARMS:
            sub = [x for x in rows(evidence, 'scores') if x['test'] == test]
            for mode in ('true', 'decoy', 'shuffle', 'refuse'):
                values = {x['group']: x for x in sub if x['policy'] == mode}
                for key in ('starts', 'scheduled', 'first_scheduled', 'second_scheduled', *e.FIELDS):
                    self.assertEqual(int(values['all'][key]),
                                     int(values['lt2'][key])+int(values['ge2'][key]))
                self.assertEqual(int(values['lt2']['reached_second']), 0)
                self.assertEqual(int(values['all']['scheduled']), 576)
            regular = [x for x in sub if x['group'] == 'all' and not x['pool']]
            contrast = next(x for x in rows(evidence, 'contrasts')
                            if x['test'] == test and x['group'] == 'all')
            for key, field in [('correct', 'best_accuracy_policy'), ('net', 'best_net_policy')]:
                top = min(regular, key=lambda x: (-int(x[key]), x['policy']))
                self.assertEqual(contrast[field], top['policy'])


if __name__ == '__main__':
    unittest.main()
