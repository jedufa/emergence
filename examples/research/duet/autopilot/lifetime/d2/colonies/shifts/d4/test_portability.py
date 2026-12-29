"""Small checks for opportunity, paired uncertainty and frozen transfer."""
import itertools
import unittest

from . import choice, reconstruct as rc, study, uncertainty as u


class Portability(unittest.TestCase):
    def test_map_balance(self):
        # First entrant of b09. Independent reference from D4 predictability.fields.
        found = rc.planned('1175623137',1360533059)
        self.assertEqual(found['G0']['hazards'],356)
        self.assertEqual(found['G0']['equal_adjacent'],185832)
        self.assertEqual(found['G0']['stationary_bad'],184)
        for m in '01':
            self.assertEqual(found['G'+m]['stationary_bad'],found['I'+m]['stationary_bad'])
            self.assertLess(found['G'+m]['stationary_changes'],found['I'+m]['stationary_changes'])

    def test_correlated_settings(self):
        # A success in three corners can recur by map or by schedule. Those tie.
        for pattern in itertools.product((0,1), repeat=4):
            got = u.consistency(pattern)
            self.assertIn(got,(-1,0,1))
            self.assertEqual(got,(pattern[0]-pattern[3])*(pattern[1]-pattern[2]))
            if sum(pattern)!=2:
                self.assertEqual(got,0)
        self.assertEqual(u.consistency((1,1,0,0)),1)
        self.assertEqual(u.consistency((1,0,1,0)),-1)
        d = u.compare([(0,0,0,0)]*3)
        self.assertIsNone(d['forecast']['interval'])
        self.assertEqual(d['consistency']['p'],1.)

    def test_exact_tails(self):
        self.assertAlmostEqual(u.sign(9,3),.14599609375)
        self.assertAlmostEqual(u.fisher(1,9,11,3),.0027594561852200836)
        self.assertAlmostEqual(u.fisher(9,14,21,117),.016617133458318757)
        self.assertAlmostEqual(u.lower(7,7),(.05/8)**(1/7))
        self.assertAlmostEqual(u.lower(1,7,.0125),1-.9875**(1/7))
        self.assertEqual(u.fisher(0,0,0,0),1.)
        self.assertEqual(u.sign(0,0),1.)
        self.assertIsNone(u.wilson(0,0))

    def test_strict_wins_and_frozen_source_choice(self):
        def row(margins):
            return {k+'_'+metric:value if metric=='margin' else 0
                    for k,value in zip(choice.SIMPLE,margins)
                    for metric in ('margin','survival','debit')}
        self.assertEqual(choice.select(row((0,0,0))),('silent','silent'))
        self.assertEqual(choice.select(row((8,-1,-1))),('two','two'))
        source,target = row((2,1,4)),row((-2,3,1))
        self.assertFalse(study.win(row((1,0,2))))
        self.assertTrue(study.win(source))
        self.assertEqual(choice.select(source),('two','intact'))
        outcome = choice.journey(source,target)
        self.assertEqual(outcome['original'],3)
        self.assertEqual(outcome['hindsight'],-2)
        self.assertEqual(outcome['fails_hindsight'],1)
        self.assertEqual(choice.journey(target,source)['original'],0)
        source['two_debit'] = -1
        self.assertFalse(study.win(source,unpaid=True))

    def test_ledger_and_assignment_errors(self):
        r = dict(earned=41,lost=11,gathers=9,travel=4,attacks=1,paid=8,
                 energy=1928,living=1926)
        self.assertEqual(rc.ledger(r),[30,-14,-8,-2])
        with self.assertRaises(ValueError):
            rc.ledger(dict(r,energy=1900))
        data = study.decode((study.HERE/'settings.csv').read_bytes())
        for wrong in (data[:-1], data+[data[0]], [dict(data[0],terminal=99999)]+data[1:]):
            with self.assertRaises(ValueError):
                study.panel(wrong)

    def test_public_recount(self):
        out = study.study()
        self.assertEqual(sum(out['patterns'].values()),161)
        self.assertEqual(out['rates']['among_anchor'],[23,8,5,9])
        self.assertEqual(out['rates']['every'],1)
        self.assertEqual(out['alternative']['extra']['every'],0)
        self.assertEqual(out['activity']['scores'],[66,0,0,0,95])
        self.assertEqual(out['primary']['forecast']['both'],9)
        self.assertEqual(out['conditional']['forecast']['target_only'],20)
        for name,n in (('entrants',161),('earlier',20)):
            group = out['choice'][name]['both']
            self.assertEqual(sum(group['original']['signs']),n)
            self.assertEqual(group['opportunities'],n*4)
        one = out['choice']['entrants']['both']['original']
        self.assertEqual(one['signs'],[21,123,17])
        self.assertEqual(one['living'],6047)
