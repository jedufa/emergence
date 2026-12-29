import unittest

if __package__:
    from . import compare as k
else:
    import compare as k


def fixture(rows):
    c=k.t.a.Cohort(len(rows),dict.fromkeys(range(3),len(rows)))
    for i,x in enumerate(k.b.CONDITIONS):
        c.alive[x]=sum(row[i] for row in rows)
        for j,y in enumerate(k.b.CONDITIONS[:i]):
            c.shared[frozenset((x,y))]=sum(row[i]*row[j] for row in rows)
    return c


class Flips(unittest.TestCase):
    def test_exact_patterns(self):
        rows=[row for i,row in enumerate(k.b.PATTERNS) if i%7 in (1,2,6)]
        c=fixture(rows)
        self.assertEqual(len(k.paired(c)),45)
        for rule in 'CF':
            j=k.b.CODES.index(rule)
            for left,right in ('WR','WX','RX'):
                m,n=[k.b.CODES.index(p+rule) for p in (left,right)]
                x=k.within(c,rule,left,right)
                self.assertEqual(x['both'],sum(r[m]!=r[j] and r[n]!=r[j] for r in rows))
                self.assertEqual(x['union'],sum(r[m]!=r[j] or r[n]!=r[j] for r in rows))
        for p in 'WRX':
            m,n=[k.b.CODES.index(p+rule) for rule in 'CF']
            self.assertEqual(k.signed(c,p),sum((row[1]-row[m])*(row[2]-row[n]) for row in rows))

    def test_missing_and_impossible(self):
        c=fixture(k.b.PATTERNS)
        del c.shared[next(iter(c.shared))]
        with self.assertRaisesRegex(ValueError,'missing'):
            k.paired(c)
        for args in [(1,2,0),(2,2,1),(3,3,7)]:
            with self.assertRaisesRegex(ValueError,'distances'):
                k.overlap(*args)
        self.assertEqual([k.predicate(a,b,70) for a,b in [(70,71),(71,71),(0,70)]],
                         ['open','yes','no'])

    def test_saved(self):
        path=k.HERE/'comparisons.json'
        if not path.exists():
            self.skipTest('pending last pair')
        self.assertEqual(k.report(),k.t.a.v.read(path))


if __name__=='__main__':
    unittest.main()
