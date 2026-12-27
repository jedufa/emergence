"""Check the packed all-history replay against a direct scalar simulator."""
import random
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.headroom import lineage as l, truth


def scalar(rows, native, word):
    state = [0]*len(rows)
    for k in range(11,-1,-1):
        signal = 1 if word & (1<<k) else -1
        state = [max(-1023,min(1023,sensor*signal+sum(state[j]*w for j,w in edges)))
                 for sensor,edges,_ in rows]
    scores = list(native)
    for value,(_,_,outputs) in zip(state,rows,strict=True):
        for k,w in enumerate(outputs):
            scores[k] += 96*w*l.sign(value)
    return scores.index(max(scores))


class PackedTest(unittest.TestCase):
    def test_decisions(self):
        rand = random.Random(427)
        for width in (0,1,3,7,10,12):
            rows = [(rand.randint(-1,1), [(j,rand.choice((-1,1))) for j in range(i)],
                     [rand.randint(-6,6) for k in range(7)]) for i in range(width)]
            for native in ([0]*7, [0,5,-11,-222,-6,32,1], [0,524288,-524288,32,3,524288,-10]):
                data = truth.winner_table(rows,native)
                self.assertEqual(len(data),4096)
                for word in [0,4095,427,1965, *[rand.randrange(4096) for _ in range(23)]]:
                    self.assertEqual(data[word],scalar(rows,native,word))

    def test_clipping_and_ties(self):
        # Sign of the last row depends on a single-unit clipping difference.
        rows = [(1,[(j,1) for j in range(i)],[0]*7) for i in range(11)]
        rows.append((0,[(j,1) for j in range(10)]+[(10,-1)], [0,-1,0,0,0,0,0]))
        table = truth.winner_table(rows,[0]*7)
        self.assertEqual(table[4095],0)
        self.assertEqual(table[0],0)
        for word in range(0,4096,29):
            self.assertEqual(table[word], scalar(rows,[0]*7,word))

    def test_all_lags(self):
        table = bytes(5 if i&(1<<6) else 0 for i in range(4096))
        for k,row in enumerate(truth.responses(table,401)):
            self.assertEqual(row,(2048,2048,0,1,1,0) if k==6 else (0,)*6)
        rand = random.Random(10)
        table = bytes(rand.randint(0,6) for _ in range(4096))
        for k,row in enumerate(truth.responses(table,253)):
            pairs = [(table[i],table[i+(1<<k)]) for i in range(4096) if not i&(1<<k)]
            expected = (sum(x!=y for x,y in pairs),sum(x!=5 and y==5 for x,y in pairs),
                        sum(x==5 and y!=5 for x,y in pairs))
            self.assertEqual(row[:3],expected)

    def test_homolog_cancellation(self):
        a,b = [0]*22,[0]*22
        a[0],a[19],a[17] = 1,1,1
        b[19] = -1
        def encode(values):
            return "".join(str(v+3) for v in values)
        copies = [l.read_strand(encode(a),"0:1:257:10:0",260,25),
                  l.read_strand(encode(b),"",260,25)]
        self.assertEqual(l.express(copies,"full")[1],0)
        for mode,sign in (("without_tags",-1),("only_tags",1)):
            rows,depth = l.express(copies,mode)
            self.assertEqual(depth,2)
            self.assertEqual(rows[1][1],[(0,sign)])
        for marker in ("0:1:257:25:0","0:1:260:10:0","0:1:257:10:0/0:1:257:10:0"):
            with self.assertRaisesRegex(ValueError,"invalid inherited link"):
                l.read_strand(encode(a),marker,260,25)
        with self.assertRaisesRegex(ValueError,"invalid inherited link"):
            l.read_strand(encode(b),"0:1:257:10:0",260,25)


if __name__=="__main__":
    unittest.main()
