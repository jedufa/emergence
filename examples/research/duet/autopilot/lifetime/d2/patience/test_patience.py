"""A flag and a refusal interval are separate sources of adaptation."""
import json
import unittest

from . import select as s


class Tests(unittest.TestCase):
    def setUp(self):
        self.rules = json.loads((s.HERE/'selected.json').read_text())
        self.full = self.rules['full']

    def test_flag(self):
        for row in s.training():
            net,trace = s.play(self.full,row)
            paid = False
            next_offer = 0
            tally = 0
            for i,take,delta,before,after,wait in trace:
                self.assertEqual(bool(before),paid)
                self.assertEqual(bool(take),i==next_offer)
                if take:
                    tally += 4 if row[i] else -8
                    next_offer = i+1 if row[i] else i+1+(6 if paid else 16)
                    paid |= bool(row[i])
                else:
                    tally -= 1
                self.assertEqual(bool(after),paid)
                self.assertEqual(wait,next_offer-i-1)
            self.assertEqual(net,tally)

    def test_matched_loss(self):
        # The exact same offers, actions and charges precede the common loss.
        row = [1,0]+[1]*18
        a,b = [s.play(self.full,row,arm)[1] for arm in ('intact','erase')]
        self.assertEqual([x[:3] for x in a[:8]],[x[:3] for x in b[:8]])
        self.assertEqual((a[1][2],b[1][2]),(-8,-8))
        self.assertEqual((a[1][5],b[1][5]),(6,16))
        self.assertEqual((a[8][1],b[8][1]),(1,0))

    def test_equal_initial_offers(self):
        for name in s.TEST:
            pairs = iter(s.tapes(name,False))
            for x in pairs:
                y = next(pairs)
                self.assertEqual([1-a for a in x],y)
                if name in ('wake','settle'):
                    self.assertEqual(x[47],x[48])

    def test_no_bit(self):
        for row in s.training():
            count = 0
            net = 0
            for i,good in enumerate(row):
                if i==count:
                    count = i+1 if good else i+7
                    net += 4 if good else -8
                else:
                    net -= 1
            self.assertEqual(net,s.play(self.rules['no_bit'],row)[0])
