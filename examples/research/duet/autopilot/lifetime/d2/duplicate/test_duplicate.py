"""Independent checks on the edit graph, costs, path counts and probabilities."""
from fractions import Fraction
from itertools import permutations
import unittest

from . import run as r

g = r.g


class EditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = r.energies(32)

    def test_graph(self):
        self.assertEqual(len(g.TABLES), 256)
        self.assertEqual(len(g.DOUBLE), 54)
        for x in g.TABLES:
            edges = g.NEIGHBORS[x]
            self.assertEqual(len(edges), 12)
            self.assertEqual(set(edges), {y for y in g.TABLES if len(g.changes(x, y)) == 1})
        for q in (0, 1, 8):
            for x, edges in g.accepts(self.raw, q).items():
                self.assertEqual(sum(edges.values()), 96)
                self.assertGreaterEqual(edges[x], 0)

    def test_reachability_price(self):
        priced = r.priced(self.raw, 32, 'reachable')
        for table in g.TABLES:
            states = r.model.rows(r.model.signed(table), 32, 8, 1)
            self.assertEqual(self.raw[table]-priced[table], any(abs(w)==2 for w in states))
        cold = r.priced(self.raw, 32, 'duplication')
        self.assertEqual(cold[g.SOURCE], self.raw[g.SOURCE]-1)
        self.assertEqual(g.accepts(self.raw, 8), g.accepts(cold, 8))

    def test_shortest_paths_by_order(self):
        changed = g.changes(g.SOURCE, g.TARGET)
        self.assertEqual(changed, (1, 2, 3))
        for price, expected in (('free', 6), ('reachable', 3)):
            scores = r.priced(self.raw, 32, price)
            self.assertIsNone(g.route(scores, 0)['target_steps'])
            accepted = []
            for order in permutations(changed):
                table = list(g.SOURCE)
                path = [scores[g.SOURCE]]
                for i in order:
                    table[i] = g.TARGET[i]
                    path.append(scores[tuple(table)])
                if path == sorted(path):
                    accepted.append(order)
            self.assertEqual(len(accepted), expected)
            self.assertEqual(g.route(scores, 8)['shortest_paths'], expected)
            if price == 'reachable':
                self.assertTrue(all(p.index(2)<p.index(1) for p in accepted))
                first = g.route(scores, 8)['first_gain_to_target']
                self.assertEqual({x for x, _ in first}, {(-1,1,1,1), (-1,1,1,2)})
            for q in (0, 1, 8):
                mass = Fraction()
                for order in accepted:
                    table = list(g.SOURCE)
                    prob = Fraction(1,12**3)
                    for i in order:
                        before = scores[tuple(table)]
                        table[i] = g.TARGET[i]
                        if before == scores[tuple(table)]:
                            prob *= Fraction(q,8)
                    mass += prob
                graph = g.accepts(scores, q)
                self.assertEqual(g.first_hits(graph, {g.TARGET}, (3,))[3], mass)

    def test_direct_pair_and_strict_trap(self):
        improving = [x for x in g.DOUBLE if self.raw[x] > self.raw[g.SOURCE]]
        self.assertEqual(improving, [(-1,2,1,1), (2,1,-2,1)])
        graph = g.accepts(self.raw, 0)
        self.assertEqual(graph[improving[0]][g.TARGET], 8)
        self.assertEqual(graph[improving[1]], {improving[1]:96})
        goals = {x for x in g.TABLES if self.raw[x]>self.raw[g.SOURCE]}
        for n, value in g.first_hits(graph, goals).items():
            self.assertEqual(value, 1-Fraction(11,12)**n)

    def test_backward_hits(self):
        # Independent recursion. Condition on the first proposal and count
        # successful continuations instead of propagating unabsorbed mass.
        for price in ('free', 'reachable'):
            scores = r.priced(self.raw, 32, price)
            for q in (0, 1, 8):
                transitions = {x:[(y, q if scores[x] == scores[y] else 8*int(scores[x]<scores[y]))
                                  for y in g.edits(x)] for x in g.TABLES}
                hit = {x:int(x == g.TARGET) for x in g.TABLES}
                expected = g.first_hits(g.accepts(scores, q), {g.TARGET})
                for n in range(1, max(g.HORIZONS)+1):
                    hit = {x:96*hit[x] + sum(p*(hit[y]-hit[x]) for y, p in transitions[x] if p)
                           for x in g.TABLES}
                    hit[g.TARGET] = 96**n
                    if n in expected:
                        self.assertEqual(Fraction(hit[g.SOURCE], 96**n), expected[n])

    def test_short_phases(self):
        raw = r.energies(20)
        self.assertEqual(raw[g.SOURCE], max(raw.values()))
        self.assertLess(raw[g.TARGET], raw[g.SOURCE])
        curve = g.first_hits(g.accepts(raw, 8), {x for x in g.TABLES if raw[x] == max(raw.values())})
        self.assertEqual(set(curve.values()), {1})

    def test_receipts(self):
        for name, body in r.render().items():
            self.assertEqual((r.HERE/name).read_bytes(), body)


if __name__ == '__main__':
    unittest.main()
