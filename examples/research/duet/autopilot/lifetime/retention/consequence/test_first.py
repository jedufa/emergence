"""Checks on intervention timing, family settlement and archived summaries."""
import csv
import json
import unittest

from . import run as r


class First(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tally=json.loads((r.HERE/'summary.json').read_bytes())
        with (r.HERE/'pivotal.csv').open() as source:
            cls.events=[(int(row['seed']),r.EVENT(*(int(row[key]) for key in r.EVENT._fields)))
                        for row in csv.DictReader(source)]

    def test_pivotal_events(self):
        for name,focal in [('focus',True),('others',False)]:
            group=[e for seed,e in self.events if (seed==r.FOCUS)==focal]
            for label,rows in [('all',group),('strict',[e for e in group if r.strict(e)])]:
                out=r.compare(rows)
                for k in ('parent','alive'):
                    self.assertEqual(self.tally[name]['last_six'][label][k],out[k])

    def test_coverage(self):
        archive=self.tally['archives']
        self.assertEqual(len(archive),17)
        self.assertEqual(sum(r['coverage']['born'] for r in archive.values()),48838)
        self.assertEqual(self.tally['first_pivots_crosschecked'],155)
        self.assertEqual(self.tally['focus']['last_six']['strict']['parent'],[9,23,-14])
        self.assertEqual(self.tally['others']['last_six']['strict']['parent'],[1,2,-1])

    def test_reject_short_reset_and_unsettled_balance(self):
        e=next(e for _,e in self.events if e.actual_parent)
        def parse(event):
            n=' '.join(map(str,event))+'\nT 1 1 100 0 7 1 14400\n'
            return r.parse(n.encode(),dict(normal_ticks=14400,normal_births=1,
                                          births=event.uid-257,normal_decisions=100))
        parse(e)
        with self.assertRaisesRegex(ValueError,'incomplete six'):
            parse(e._replace(choice=7))
        with self.assertRaisesRegex(ValueError,'settlement'):
            parse(e._replace(actual_balance=e.actual_ready-30))
        with self.assertRaisesRegex(ValueError,'substitution'):
            parse(e._replace(altered_action=e.actual_action))


if __name__=='__main__':
    unittest.main()
